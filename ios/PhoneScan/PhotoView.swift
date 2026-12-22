import MetalKit
import MetalSplatter
import SwiftUI
import simd

/// When the newest finished depth sort began. Written from the renderer's sorting thread.
final class SortClock: @unchecked Sendable {
    private let lock = NSLock()
    private var began: CFTimeInterval = 0, done: CFTimeInterval = 0

    func start() { lock.withLock { began = CACurrentMediaTime() } }
    func finish() { lock.withLock { done = began } }
    var latest: CFTimeInterval { lock.withLock { done } }
}

/// Where the photo view is seen from.
enum PhotoAngle: CaseIterable {
    case behind, above, eyes

    var next: PhotoAngle { self == .behind ? .above : self == .above ? .eyes : .behind }
    var symbol: String { self == .behind ? "figure.stand" : self == .above ? "square.3.layers.3d.top.filled" : "eye" }
    var label: String {
        switch self {
        case .behind: return "Seen from behind. Switch to from above"
        case .above: return "Seen from above. Switch to Pioneer's eyes"
        case .eyes: return "Through Pioneer's eyes. Switch to from behind"
        }
    }
}

/// The photoreal view of the map: you stand inside the room, drawn from a Gaussian splat
/// (`robot_link/splat.py`). Drag to look, tap the floor to walk there, pinch to step forward or
/// back. The humanoid stands where it is on the map; with "Follow me" on it walks where you walk and
/// the camera trails behind it, looks down from above with the ceiling off, or looks through its eyes.
struct PhotoView: UIViewRepresentable {
    let file: URL
    var occluder: Occluder?
    var angle: PhotoAngle
    /// The connected robot's own model; nil draws the built-in Pioneer.
    var robotModel: (id: String, data: Data)?
    var route: [SIMD3<Float>]
    /// Where each route camera looked (unit vectors), for the start view and the tour.
    var looks: [SIMD3<Float>]
    var you: PhoneFollow.MapPose?
    var following: Bool
    var robot: RobotLink.Pose?
    /// Keeps the walk out of walls and furniture (nil: no floor map).
    var free: FreeSpace?
    var command: MapCommand?
    /// true once the room is on screen, false if it couldn't be opened.
    var onLoad: (Bool) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm      // not _srgb: see `SplatFile.colorTable`
        view.depthStencilPixelFormat = .invalid
        view.framebufferOnly = false             // the robot is drawn through an sRGB view of it
        (view.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        view.contentScaleFactor = Coordinator.sharpness[0]
        view.preferredFramesPerSecond = 60
        view.backgroundColor = .black
        view.isAccessibilityElement = true
        view.accessibilityLabel = "Photo view of the room"
        let c = context.coordinator
        c.lastCommand = command                  // only commands given from now on
        c.attach(to: view)
        update(c)
        c.placeAtStart()
        c.stage?.setOccluder(occluder)
        c.load(file, onLoad: onLoad)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let c = context.coordinator
        update(c)
        if c.file != file {
            c.stage?.setOccluder(occluder)
            c.load(file, onLoad: onLoad)
        }
        if let command, command != c.lastCommand {
            c.lastCommand = command
            c.run(command.kind)
        }
    }

    private func update(_ c: Coordinator) {
        c.route = route
        c.looks = looks
        c.free = free
        c.robot = robot
        c.you = you
        c.following = following
        c.setAngle(angle)
        c.occluder = occluder
        c.stage?.setRobot(robotModel)
    }

    static func dismantleUIView(_ view: MTKView, coordinator: Coordinator) {
        view.isPaused = true
        view.delegate = nil
        coordinator.loading?.cancel()
    }

    /// A camera in the map frame: metres, z up, yaw CCW from +x, pitch up from level (radians).
    struct Eye: Equatable {
        var p = SIMD3<Float>(0, 0, 1.45)
        var yaw: Float = 0
        var pitch: Float = -0.15

        var forward: SIMD3<Float> { SIMD3(cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch)) }
        var right: SIMD3<Float> { SIMD3(sin(yaw), -cos(yaw), 0) }
        var up: SIMD3<Float> { simd_cross(right, forward) }

        /// Map frame -> camera frame (x right, y up, looking down -z).
        var viewMatrix: simd_float4x4 {
            let r = right, u = up, b = -forward
            return simd_float4x4(columns: (SIMD4(r.x, u.x, b.x, 0), SIMD4(r.y, u.y, b.y, 0), SIMD4(r.z, u.z, b.z, 0),
                                           SIMD4(-simd_dot(r, p), -simd_dot(u, p), -simd_dot(b, p), 1)))
        }

        init(p: SIMD3<Float> = SIMD3(0, 0, 1.45), yaw: Float = 0, pitch: Float = -0.15) {
            self.p = p; self.yaw = yaw; self.pitch = pitch
        }

        /// Standing at `p`, looking at the point `at`.
        init(p: SIMD3<Float>, at: SIMD3<Float>) {
            let d = at - p
            self.init(p: p, yaw: atan2(d.y, d.x), pitch: atan2(d.z, max(0.01, simd_length(SIMD2(d.x, d.y)))))
        }

        init(p: SIMD3<Float>, look: SIMD3<Float>) {
            let l = simd_normalize(look)
            self.init(p: p, yaw: atan2(l.y, l.x), pitch: min(0.1, max(-0.5, asin(min(1, max(-1, l.z))))))
        }

        /// Part of the way to `b`, turning the short way round.
        func moved(toward b: Eye, by f: Float) -> Eye {
            Eye(p: p + (b.p - p) * f, yaw: yaw + remainder(b.yaw - yaw, 2 * .pi) * f, pitch: pitch + (b.pitch - pitch) * f)
        }
    }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate, UIGestureRecognizerDelegate {
        var route: [SIMD3<Float>] = []
        var looks: [SIMD3<Float>] = []
        var free: FreeSpace?
        var robot: RobotLink.Pose?
        var you: PhoneFollow.MapPose?
        var following = false
        var occluder: Occluder?
        private(set) var stage: PhotoStage?
        var lastCommand: MapCommand?
        private(set) var file: URL?
        private(set) var loading: Task<Void, Never>?

        private static let fovY: Float = 65 * .pi / 180
        private weak var view: MTKView?
        private var queue: MTLCommandQueue?
        private var renderer: SplatRenderer?
        private var eye = Eye()
        private var goal: Eye?                          // walking there
        /// The humanoid: where it stands, how far through its stride, 0 standing to 1 walking.
        private var body: (p: SIMD2<Float>, yaw: Float)?
        private var phase: Float = 0
        private var stride: Float = 0
        /// Where the humanoid has been, for the camera to trail along; the first point is the seed.
        private var trail: [SIMD2<Float>] = []
        private static let chase: Float = 2.2, chaseHeight: Float = 1.5
        private var angle: PhotoAngle = .behind
        /// The view from above circles this spot: the humanoid, or the middle of the scan.
        private var pivot: SIMD2<Float>?
        private var turn: Float = 0, tilt: Float = 0.95, distance: Float = 4.4
        /// Two fingers moved the view this far off the humanoid.
        private var shift: SIMD2<Float> = .zero
        /// Dragged while following from behind: the camera circles the humanoid where the hand put it, until Recenter.
        private var hand: (turn: Float, tilt: Float, distance: Float)?
        private var top: ChunkID?                        // ceiling and upper walls
        private var topOpen = false
        private var tour: [(at: Float, eye: Eye)] = []   // seconds from its start
        private var tourTime: Float = 0
        private var drawn: Eye?
        private var lastChange = CACurrentMediaTime()
        private var lastDraw = CACurrentMediaTime()
        private let sorts = SortClock()
        /// Pixels per point: fewer when the phone can't keep up (Low Power Mode, a warm phone), which matters
        /// more for smooth walking than sharpness does.
        static let sharpness: [CGFloat] = [2, 1.6, 1.3, 1]
        private var sharpnessStep = 0
        private var gpuTime = 0.0                        // seconds per frame, smoothed
        private var lastSharpness = CACurrentMediaTime()
        private var drawnSort: CFTimeInterval = 0        // when the order used by the last frame began being sorted

        func attach(to view: MTKView) {
            self.view = view
            queue = view.device?.makeCommandQueue()
            stage = view.device.map { PhotoStage(device: $0, fovY: Self.fovY) }
            view.delegate = self
            let look = UIPanGestureRecognizer(target: self, action: #selector(onLook(_:)))
            look.maximumNumberOfTouches = 1
            let tap = UITapGestureRecognizer(target: self, action: #selector(onTap(_:)))
            let pinch = UIPinchGestureRecognizer(target: self, action: #selector(onPinch(_:)))
            let slide = UIPanGestureRecognizer(target: self, action: #selector(onSlide(_:)))
            slide.minimumNumberOfTouches = 2
            slide.delegate = self
            pinch.delegate = self
            [look, tap, pinch, slide].forEach(view.addGestureRecognizer)
        }

        /// Reads the file away from the main thread, then shows it.
        func load(_ file: URL, onLoad: @escaping (Bool) -> Void) {
            self.file = file
            loading?.cancel()
            renderer = nil
            guard let device = view?.device else { DispatchQueue.main.async { onLoad(false) }; return }
            let sorts = sorts
            loading = Task { [weak self] in
                do {
                    let (ready, top) = try await Task.detached(priority: .userInitiated) {
                        let r = try SplatRenderer(device: device, colorFormat: .bgra8Unorm, depthFormat: .invalid,
                                                  sampleCount: 1, maxViewCount: 1, maxSimultaneousRenders: 3,
                                                  clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1))
                        r.onSortStart = { sorts.start() }
                        r.onSortComplete = { _ in sorts.finish() }
                        // already stored in a good drawing order, so no need to sort it here
                        let parts = try SplatFile.chunks(file, device: device)
                        if parts.room.splatCount > 0 { await r.addChunk(parts.room, sortByLocality: false) }
                        let top = parts.top.splatCount > 0 ? await r.addChunk(parts.top, sortByLocality: false) : nil
                        return (r, top)
                    }.value
                    guard !Task.isCancelled else { return }
                    self?.renderer = ready
                    self?.top = top
                    self?.topOpen = false
                    self?.drawn = nil
                    onLoad(true)
                } catch {
                    if !Task.isCancelled { onLoad(false) }
                }
            }
        }

        // MARK: Moving

        /// Where you are if the phone was found, else where the scan started.
        func placeAtStart() {
            if let b = bodyGoal {
                body = b
                if let c = chaseEye(b) { eye = c; return }
            }
            if let start { eye = start }
        }

        private var start: Eye? {
            guard let p = route.first else { return nil }
            return looks.first.map { Eye(p: p, look: $0) } ?? Eye(p: p)
        }

        func setAngle(_ a: PhotoAngle) {
            guard a != angle else { return }
            angle = a
            hand = nil
            shift = .zero
            goal = nil
            switch a {
            case .above:
                turn = eye.yaw
                pivot = nil
            case .behind:
                goal = body.flatMap(chaseEye) ?? start
            case .eyes:
                goal = body.map { Eye(p: SIMD3($0.p.x, $0.p.y, Self.chaseHeight), yaw: $0.yaw) } ?? start
            }
        }

        /// Looking down at the humanoid (or the room) from outside, ceiling off.
        private func aerialCamera(_ dt: Float) {
            let middle: SIMD2<Float> = route.isEmpty ? .zero : route.reduce(SIMD2<Float>.zero) { $0 + SIMD2($1.x, $1.y) } / Float(route.count)
            let want = (body?.p ?? middle) + shift
            let now = pivot.map { $0 + (want - $0) * (1 - exp(-dt / 0.3)) } ?? want
            pivot = now
            let c = cos(tilt), dir = SIMD3(cos(turn) * c, sin(turn) * c, -sin(tilt))
            let view = Eye(p: SIMD3(now.x, now.y, 0.6) - dir * distance, yaw: turn, pitch: -tilt)
            let next = eye.moved(toward: view, by: 1 - exp(-dt / 0.15))
            eye = simd_distance(next.p, view.p) < 0.002 ? view : next   // settle, so drawing can pause
        }

        /// Takes the top off once the camera rises above it, and puts it back on the way down.
        private func updateTop() {
            let open = eye.p.z > SplatFile.cut + 0.4
            guard open != topOpen, let renderer else { return }
            topOpen = open
            stage?.openTop(open)
            if let top { Task { await renderer.setChunkEnabled(top, enabled: !open) } }
            lastChange = CACurrentMediaTime()
        }

        func run(_ kind: MapCommand.Kind) {
            tour = []
            goal = nil
            hand = nil
            shift = .zero
            switch kind {
            case .recenter:
                if angle == .above { (turn, tilt, distance) = (eye.yaw, 0.95, 4.4) } else { goal = start }
            case .locateRobot:
                if let b = bodyGoal { trail = []; goal = chaseEye(b) }
            case .flyThrough: startTour()
            case .topDown: break
            }
        }

        // MARK: The humanoid

        /// Where it should stand: on the tour, with this phone, or where it last found itself.
        private var bodyGoal: (p: SIMD2<Float>, yaw: Float)? {
            if !tour.isEmpty { return tourBody }
            if let you {                                // the phone is held ~0.3 m in front of the person
                let p = SIMD2(you.x, you.y) - 0.3 * SIMD2(cos(you.yaw), sin(you.yaw))
                guard let free else { return (p, you.yaw) }
                guard let ok = free.step(from: body?.p, toward: p) else { return body }
                return (ok, you.yaw)
            }
            if let r = robot, r.ok { return (SIMD2(Float(r.x), Float(r.y)), Float(r.yaw_deg) * .pi / 180) }
            return nil
        }

        private func moveBody(_ dt: Float) {
            guard let g = bodyGoal else { body = nil; return }
            guard let b = body, simd_distance(b.p, g.p) < 1.5 else {   // first sight, or a jump to a new fix
                body = g
                trail = []
                stride = 0
                return
            }
            let f = 1 - exp(-dt / 0.18)
            var step = (g.p - b.p) * f
            if simd_length(step) < 0.0004 { step = .zero }
            let moved = simd_length(step), speed = dt > 0 ? moved / dt : 0
            body = (b.p + step, b.yaw + remainder(g.yaw - b.yaw, 2 * .pi) * f)
            phase += moved / 0.55 * .pi                  // 0.55 m per step
            stride += ((speed > 0.12 ? 1 : 0) - stride) * (1 - exp(-dt / 0.2))
            if stride < 0.01 { stride = 0 }
            if let now = body?.p, let last = trail.last, simd_distance(now, last) > 0.05 {
                trail.append(now)
                if trail.count > 600 { trail.remove(at: 1) }
            }
        }

        /// The view from behind the humanoid, looking at its chest. The camera stays on ground the scan or
        /// the humanoid has walked, which is where the splat looks right, and on this side of any wall.
        private func chaseEye(_ b: (p: SIMD2<Float>, yaw: Float)) -> Eye? {
            // boxed in by its own trail (small rooms): look for a better place to stand
            if !trail.isEmpty, trail.allSatisfy({ simd_distance($0, b.p) < 1.4 }) { trail = [] }
            if trail.isEmpty {
                let ideal = b.p - Self.chase * SIMD2(cos(b.yaw), sin(b.yaw))
                func cost(_ q: SIMD2<Float>) -> Float {
                    let off: Float = abs(simd_distance(q, b.p) - Self.chase)
                    let wall: Float = occluder?.blocks(q, b.p) == true ? 10 : 0
                    return simd_distance(q, ideal) + 2 * off + wall
                }
                // somewhere the scan was filmed from if it's about right, else any clear floor around the humanoid
                var best = ideal, bestCost = Float.infinity
                for q in route.map({ SIMD2($0.x, $0.y) }) where cost(q) < bestCost { (best, bestCost) = (q, cost(q)) }
                for k in 0..<24 {
                    let a: Float = b.yaw + Float(k) * .pi / 12
                    let q: SIMD2<Float> = b.p + Self.chase * SIMD2(cos(a), sin(a))
                    let c: Float = cost(q) + 0.8
                    if c < bestCost, clearSpot(near: q, reach: 0.05) != nil { (best, bestCost) = (q, c) }
                }
                trail = [best]
            }
            var i = trail.lastIndex { simd_distance($0, b.p) >= Self.chase } ?? 0
            while i + 1 < trail.count, simd_distance(trail[i + 1], b.p) > 0.9, occluder?.blocks(trail[i], b.p) == true { i += 1 }
            let q = trail[i]
            guard simd_distance(q, b.p) > 0.2 else { return nil }
            return Eye(p: SIMD3(q.x, q.y, Self.chaseHeight), at: SIMD3(b.p.x, b.p.y, 0.95))
        }

        /// Glides toward the chase view, always turned to the humanoid.
        private func chaseCamera(_ dt: Float) {
            guard let b = body else { return }
            if let hand { return handCamera(b.p, hand, dt) }
            guard let c = chaseEye(b) else { return }
            // Round the humanoid, not through it: when it turns back, the camera has to change sides.
            let from = SIMD2(eye.p.x, eye.p.y) - b.p, to = SIMD2(c.p.x, c.p.y) - b.p
            let near = simd_length(from), f = 1 - exp(-dt / 0.45)
            var p = eye.p + (c.p - eye.p) * f
            if near > 0.05, near < 4 {
                let a = atan2(from.y, from.x), most = 1.8 * dt
                let swing = min(most, max(-most, remainder(atan2(to.y, to.x) - a, 2 * .pi) * f))
                let r = max(near + (simd_length(to) - near) * f, min(1.1, near + 1.5 * dt))
                (p.x, p.y) = (b.p.x + r * cos(a + swing), b.p.y + r * sin(a + swing))
            }
            let toward = SIMD2(b.p.x - p.x, b.p.y - p.y)
            guard simd_length(toward) > 0.3 else { eye.p = p; return }
            let look = Eye(p: p, at: SIMD3(b.p.x, b.p.y, 0.95))
            eye = Eye(p: p, yaw: eye.yaw, pitch: eye.pitch).moved(toward: look, by: 1 - exp(-dt / 0.25))
        }

        /// The view the fingers chose, moving along with the humanoid.
        private func handCamera(_ at: SIMD2<Float>, _ h: (turn: Float, tilt: Float, distance: Float), _ dt: Float) {
            let c = cos(h.tilt), dir = SIMD3(cos(h.turn) * c, sin(h.turn) * c, -sin(h.tilt))
            let focus = SIMD3(at.x + shift.x, at.y + shift.y, 0.95)
            var p = focus - dir * h.distance
            p.z = max(p.z, 0.2)
            eye = eye.moved(toward: Eye(p: p, at: focus), by: 1 - exp(-dt / 0.12))
        }

        /// Takes over the chase camera from where it is.
        private func takeHand() -> Bool {
            guard following, angle == .behind, let b = body else { return false }
            if hand == nil {
                let d = SIMD3(b.p.x, b.p.y, 0.95) - eye.p
                hand = (atan2(d.y, d.x), atan2(-d.z, simd_length(SIMD2(d.x, d.y))), min(9, max(1, simd_length(d))))
            }
            return true
        }

        /// The scan route again, with the shake smoothed out, at an easy walking and turning speed.
        private func startTour() {
            let n = route.count
            guard n > 2, looks.count == n else { return }
            func smooth(_ a: [SIMD3<Float>], _ sigma: Float) -> [SIMD3<Float>] {
                let r = Int(3 * sigma)
                return (0..<n).map { i in
                    var sum = SIMD3<Float>(), w: Float = 0
                    for j in max(0, i - r)...min(n - 1, i + r) {
                        let d = Float(j - i) / sigma, k = exp(-0.5 * d * d)
                        sum += a[j] * k
                        w += k
                    }
                    return sum / w
                }
            }
            let p = smooth(route, 4), l = smooth(looks, 5).map { simd_normalize($0 + SIMD3(1e-5, 0, 0)) }
            var t: Float = 0
            for i in 0..<n {
                if i > 0 {
                    let turn = acos(min(1, max(-1, simd_dot(l[i], l[i - 1]))))
                    t += max(simd_distance(p[i], p[i - 1]) / 0.6, turn / 0.5, 0.03)
                }
                tour.append((t, Eye(p: p[i], look: l[i])))
            }
            tourTime = tour[0].at                        // starts on the route
            trail = []
            if let b = tourBody { body = b }
        }

        /// The scan camera at this moment of the tour, nil when it's over.
        private var tourEye: Eye? {
            guard let i = tour.firstIndex(where: { $0.at > tourTime }), i > 0 else { return nil }
            let a = tour[i - 1], b = tour[i]
            return a.eye.moved(toward: b.eye, by: (tourTime - a.at) / max(b.at - a.at, 1e-4))
        }

        /// The humanoid on the tour walks where the scan was walked, facing the way it goes.
        private var tourBody: (p: SIMD2<Float>, yaw: Float)? {
            guard let e = tourEye else { return body }
            let p = SIMD2(e.p.x, e.p.y)
            let ahead = tour.first { $0.at > tourTime && simd_distance(SIMD2($0.eye.p.x, $0.eye.p.y), p) > 0.25 }?.eye.p
            guard let ahead else { return (p, body?.yaw ?? e.yaw) }
            return (p, atan2(ahead.y - p.y, ahead.x - p.x))
        }

        /// One step of whatever is moving the humanoid and the camera.
        private func advance(_ dt: Float) {
            if following { tour = []; goal = nil }
            if !tour.isEmpty {
                tourTime += dt
                if tourEye == nil { tour = [] }
            }
            let touring = !tour.isEmpty
            // after a tour the humanoid stays where it ended until there is a real position to show
            if touring || you != nil || robot?.ok == true { moveBody(dt) } else { stride = 0 }
            if angle == .above {
                aerialCamera(dt)
            } else if following || touring {
                if angle == .behind { chaseCamera(dt) }
                else if following, let you {
                    let target = Eye(p: SIMD3(you.x, you.y, you.z), yaw: you.yaw, pitch: you.pitch)
                    eye = eye.moved(toward: target, by: 1 - exp(-dt / 0.12))
                } else if let e = tourEye {
                    eye = eye.moved(toward: e, by: 1 - exp(-dt / 0.2))
                }
            } else if let g = goal {
                eye = eye.moved(toward: g, by: 1 - exp(-dt / 0.35))
                if simd_distance(eye.p, g.p) < 0.01, abs(remainder(eye.yaw - g.yaw, 2 * .pi)) < 0.005 { goal = nil }
            }
        }

        @objc private func onLook(_ g: UIPanGestureRecognizer) {
            guard let view else { return }
            let d = g.translation(in: view)
            g.setTranslation(.zero, in: view)
            if angle == .above {
                turn += Float(d.x) * 0.008
                tilt = min(1.5, max(0.5, tilt + Float(d.y) * 0.006))
                return
            }
            if takeHand(), var h = hand {
                h.turn += Float(d.x) * 0.008
                h.tilt = min(1.5, max(-0.3, h.tilt + Float(d.y) * 0.006))
                hand = h
                return
            }
            guard !following else { return }
            tour = []
            goal = nil
            let k = Self.fovY / Float(max(view.bounds.height, 1))   // the room sticks to the finger
            eye.yaw += Float(d.x) * k
            eye.pitch = min(1.2, max(-1.2, eye.pitch + Float(d.y) * k))
        }

        @objc private func onPinch(_ g: UIPinchGestureRecognizer) {
            if angle == .above {
                distance = min(9, max(2.5, distance / Float(max(g.scale, 0.1))))
                g.scale = 1
                return
            }
            if takeHand(), var h = hand {
                h.distance = min(9, max(1, h.distance / Float(max(g.scale, 0.1))))
                hand = h
                g.scale = 1
                return
            }
            guard !following else { return }
            tour = []
            goal = nil
            let step = Float(log(max(g.scale, 0.1))) * 1.5
            g.scale = 1
            let to = SIMD2(eye.p.x + cos(eye.yaw) * step, eye.p.y + sin(eye.yaw) * step)
            guard let ok = clearSpot(near: to, reach: 0.3) else { return }
            eye.p.x = ok.x
            eye.p.y = ok.y
        }

        /// Two fingers slide the room under the camera.
        @objc private func onSlide(_ g: UIPanGestureRecognizer) {
            guard let view, view.bounds.height > 0 else { return }
            let d = g.translation(in: view)
            g.setTranslation(.zero, in: view)
            let free = !following && angle != .above
            guard angle == .above || free || takeHand() else { return }
            let away = angle == .above ? distance : hand?.distance ?? 2.5
            let k = 2 * tan(Self.fovY / 2) * away / Float(view.bounds.height)
            let ahead = SIMD2(cos(eye.yaw), sin(eye.yaw)), right = SIMD2(ahead.y, -ahead.x)
            let move = ahead * (Float(d.y) * k) - right * (Float(d.x) * k)
            if free {
                tour = []
                goal = nil
                guard let ok = clearSpot(near: SIMD2(eye.p.x, eye.p.y) + move, reach: 0.3) else { return }
                (eye.p.x, eye.p.y) = (ok.x, ok.y)
            } else {
                shift += move
                let far = simd_length(shift)
                if far > 8 { shift *= 8 / far }
            }
        }

        /// Pinching and sliding with the same two fingers.
        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
            g.numberOfTouches >= 2 || other.numberOfTouches >= 2
        }

        /// Walk to the spot on the floor that was tapped.
        @objc private func onTap(_ g: UITapGestureRecognizer) {
            guard !following, angle != .above, let view, view.bounds.height > 0 else { return }
            let at = g.location(in: view), t = tan(Self.fovY / 2), h = Float(view.bounds.height)
            let x = (2 * Float(at.x) - Float(view.bounds.width)) / h * t, y = (1 - 2 * Float(at.y) / h) * t
            let ray = simd_normalize(eye.forward + eye.right * x + eye.up * y)
            guard ray.z < -0.05 else { return }
            let d = min(eye.p.z / -ray.z, 6)
            guard let ok = clearSpot(near: SIMD2(eye.p.x + ray.x * d, eye.p.y + ray.y * d), reach: 1) else { return }
            tour = []
            goal = Eye(p: SIMD3(ok.x, ok.y, eye.p.z), yaw: eye.yaw, pitch: eye.pitch)
        }

        private func clearSpot(near p: SIMD2<Float>, reach: Float) -> SIMD2<Float>? {
            guard let free else { return p }
            return free.nearestFree(p, reach: reach)
        }

        // MARK: Drawing

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { drawn = nil }

        func draw(in view: MTKView) {
            let now = CACurrentMediaTime()
            advance(Float(min(now - lastDraw, 0.1)))
            lastDraw = now
            updateTop()
            // Still camera, nothing to do: saves battery. First the splats must have been drawn in the right
            // order for this view: they're sorted in the background, which can take a while.
            if drawn != eye || stride > 0 { lastChange = now }
            let settled = drawnSort > lastChange + 0.05 || now - lastChange > 15
            if now - lastChange > 1, settled { return }
            let size = view.drawableSize
            guard let renderer, renderer.isReadyToRender, size.width > 0, size.height > 0,
                  let drawable = view.currentDrawable, let buffer = queue?.makeCommandBuffer() else { return }
            let near = Float(PhotoStage.near), far = Float(PhotoStage.far)
            let ys = 1 / tan(Self.fovY / 2), xs = ys * Float(size.height / size.width), zs = far / (near - far)
            let projection = simd_float4x4(columns: (SIMD4(xs, 0, 0, 0), SIMD4(0, ys, 0, 0),
                                                     SIMD4(0, 0, zs, -1), SIMD4(0, 0, zs * near, 0)))
            let viewport = SplatRenderer.ViewportDescriptor(
                viewport: MTLViewport(originX: 0, originY: 0, width: Double(size.width), height: Double(size.height), znear: 0, zfar: 1),
                projectionMatrix: projection, viewMatrix: eye.viewMatrix,
                screenSize: SIMD2(Int(size.width), Int(size.height)))
            let order = sorts.latest
            let shown = (try? renderer.render(viewports: [viewport], colorTexture: drawable.texture, colorStoreAction: .store,
                                              depthTexture: nil, rasterizationRateMap: nil, renderTargetArrayLength: 0,
                                              accessTimeout: 0, sortTimeout: 0, to: buffer)) ?? false
            if shown {
                drawnSort = order
                // not when the camera is inside it (its own eyes, or walking through)
                if let stage, let b = body, eye.p.z > 2 || simd_distance(b.p, SIMD2(eye.p.x, eye.p.y)) > 0.55 {
                    stage.pose(at: b.p, yaw: b.yaw, phase: phase, amount: stride)
                    stage.draw(eye: eye, into: drawable.texture, buffer: buffer)
                }
                buffer.present(drawable)
                drawn = eye
            }
            buffer.addCompletedHandler { [weak self] done in
                let took = done.gpuEndTime - done.gpuStartTime
                Task { @MainActor in self?.pace(took) }
            }
            buffer.commit()
        }

        /// Keeps drawing under about 20 ms a frame by trading sharpness.
        private func pace(_ took: Double) {
            guard took > 0, took < 1 else { return }
            gpuTime += (took - gpuTime) * 0.1
            let now = CACurrentMediaTime(), since = now - lastSharpness
            var step = sharpnessStep
            if gpuTime > 0.020, since > 1, step < Self.sharpness.count - 1 { step += 1 }
            else if gpuTime < 0.007, since > 6, step > 0 { step -= 1 }
            guard step != sharpnessStep else { return }
            let ratio = Double(Self.sharpness[step] / Self.sharpness[sharpnessStep])
            sharpnessStep = step
            gpuTime *= ratio * ratio
            lastSharpness = now
            view?.contentScaleFactor = Self.sharpness[step]
        }
    }
}

/// Reads the 32-byte-per-splat file that robot_link/splat.py writes.
enum SplatFile {
    static let bytesPerSplat = 32
    /// From above, everything reaching higher than this comes off, like the 3D map's low walls (metres).
    static let cut: Float = 1.45

    enum Problem: Error { case empty }

    /// Splats are trained by blending plain sRGB values. MetalSplatter turns colours into linear light first,
    /// which looks washed out where many faint splats overlap. Storing each colour one gamma step
    /// brighter cancels that, so with a plain (non-sRGB) target the blend is the one it was trained with.
    static let colorTable: [Float] = (0..<256).map { i in
        let v = Float(i) / 255
        let s = v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055
        return (s - 0.5) / 0.28209479177387814
    }

    /// The room, and separately its ceiling and upper walls.
    static func chunks(_ file: URL, device: MTLDevice) throws -> (room: SplatChunk, top: SplatChunk) {
        let data = try Data(contentsOf: file, options: .mappedIfSafe)
        let n = data.count / bytesPerSplat
        guard n > 0 else { throw Problem.empty }
        func isTop(_ raw: UnsafeRawBufferPointer, _ o: Int) -> Bool {
            func float(_ k: Int) -> Float { raw.loadUnaligned(fromByteOffset: o + 4 * k, as: Float.self) }
            return float(2) + max(float(3), float(4), float(5)) > cut
        }
        let high = data.withUnsafeBytes { raw in (0..<n).reduce(0) { $0 + (isTop(raw, $1 * bytesPerSplat) ? 1 : 0) } }
        let room = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: n - high)
        let top = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: high)
        let table = colorTable
        data.withUnsafeBytes { raw in
            for i in 0..<n {
                let o = i * bytesPerSplat
                func float(_ k: Int) -> Float { raw.loadUnaligned(fromByteOffset: o + 4 * k, as: Float.self) }
                func byte(_ k: Int) -> Int { Int(raw[o + 24 + k]) }
                func turn(_ k: Int) -> Float { Float(byte(4 + k)) - 128 }
                (isTop(raw, o) ? top : room).append(EncodedSplatPoint(
                    position: SIMD3(float(0), float(1), float(2)),
                    colorSH0: SIMD3(table[byte(0)], table[byte(1)], table[byte(2)]),
                    opacity: Float(byte(3)) / 255,
                    scale: SIMD3(float(3), float(4), float(5)),
                    rotation: simd_quatf(ix: turn(1), iy: turn(2), iz: turn(3), r: turn(0)).normalized))
            }
        }
        return (SplatChunk(splats: room), SplatChunk(splats: top))
    }
}
