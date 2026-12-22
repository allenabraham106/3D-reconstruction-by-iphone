import MetalKit
import MetalSplatter
import SwiftUI
import simd

/// The photoreal view of the map: you stand inside the room, drawn from a Gaussian splat
/// (`robot_link/splat.py`). Drag to look, tap the floor to walk there, pinch to step forward or
/// back. With "Follow me" on, the view moves and turns with this phone.
struct PhotoView: UIViewRepresentable {
    let file: URL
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
        (view.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        view.contentScaleFactor = min(2, UIScreen.main.scale)
        view.preferredFramesPerSecond = 60
        view.backgroundColor = .black
        view.isAccessibilityElement = true
        view.accessibilityLabel = "Photo view of the room"
        let c = context.coordinator
        c.lastCommand = command                  // only commands given from now on
        update(c)
        c.placeAtStart()
        c.attach(to: view)
        c.load(file, onLoad: onLoad)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let c = context.coordinator
        update(c)
        if c.file != file { c.load(file, onLoad: onLoad) }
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
        var lastCommand: MapCommand?
        private(set) var file: URL?
        private(set) var loading: Task<Void, Never>?

        private static let fovY: Float = 65 * .pi / 180
        private weak var view: MTKView?
        private var queue: MTLCommandQueue?
        private var renderer: SplatRenderer?
        private var eye = Eye()
        private var goal: Eye?                          // walking there
        private var tour: [(at: Float, eye: Eye)] = []   // seconds from its start
        private var tourTime: Float = 0
        private var drawn: Eye?
        private var lastChange = CACurrentMediaTime()
        private var lastDraw = CACurrentMediaTime()

        func attach(to view: MTKView) {
            self.view = view
            queue = view.device?.makeCommandQueue()
            view.delegate = self
            let look = UIPanGestureRecognizer(target: self, action: #selector(onLook(_:)))
            look.maximumNumberOfTouches = 1
            let tap = UITapGestureRecognizer(target: self, action: #selector(onTap(_:)))
            let pinch = UIPinchGestureRecognizer(target: self, action: #selector(onPinch(_:)))
            [look, tap, pinch].forEach(view.addGestureRecognizer)
        }

        /// Reads the file away from the main thread, then shows it.
        func load(_ file: URL, onLoad: @escaping (Bool) -> Void) {
            self.file = file
            loading?.cancel()
            renderer = nil
            guard let device = view?.device else { DispatchQueue.main.async { onLoad(false) }; return }
            loading = Task { [weak self] in
                do {
                    let ready = try await Task.detached(priority: .userInitiated) {
                        let r = try SplatRenderer(device: device, colorFormat: .bgra8Unorm, depthFormat: .invalid,
                                                  sampleCount: 1, maxViewCount: 1, maxSimultaneousRenders: 3,
                                                  clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1))
                        // already stored in a good drawing order, so no need to sort it here
                        await r.addChunk(try SplatFile.chunk(file, device: device), sortByLocality: false)
                        return r
                    }.value
                    guard !Task.isCancelled else { return }
                    self?.renderer = ready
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
            if let you { eye = Eye(p: SIMD3(you.x, you.y, you.z), yaw: you.yaw, pitch: you.pitch) }
            else if let start { eye = start }
        }

        private var start: Eye? {
            guard let p = route.first else { return nil }
            return looks.first.map { Eye(p: p, look: $0) } ?? Eye(p: p)
        }

        func run(_ kind: MapCommand.Kind) {
            tour = []
            goal = nil
            switch kind {
            case .recenter: goal = start
            case .locateRobot:
                if let you { goal = Eye(p: SIMD3(you.x, you.y, you.z), yaw: you.yaw, pitch: you.pitch) }
                else if let r = robot, r.ok {
                    goal = Eye(p: SIMD3(Float(r.x), Float(r.y), eye.p.z), yaw: Float(r.yaw_deg) * .pi / 180)
                }
            case .flyThrough: startTour()
            case .topDown: break
            }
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
            var t: Float = 1.2                            // first glide to the start
            for i in 0..<n {
                if i > 0 {
                    let turn = acos(min(1, max(-1, simd_dot(l[i], l[i - 1]))))
                    t += max(simd_distance(p[i], p[i - 1]) / 0.6, turn / 0.5, 0.03)
                }
                tour.append((t, Eye(p: p[i], look: l[i])))
            }
            tour.insert((0, eye), at: 0)
            tourTime = 0
        }

        /// One step of whatever is moving the camera.
        private func advance(_ dt: Float) {
            if following, let you {
                tour = []
                goal = nil
                let target = Eye(p: SIMD3(you.x, you.y, you.z), yaw: you.yaw, pitch: you.pitch)
                eye = eye.moved(toward: target, by: 1 - exp(-dt / 0.12))
            } else if !tour.isEmpty {
                tourTime += dt
                guard let i = tour.firstIndex(where: { $0.at > tourTime }), i > 0 else {
                    if let last = tour.last { eye = last.eye }
                    tour = []
                    return
                }
                let a = tour[i - 1], b = tour[i]
                eye = a.eye.moved(toward: b.eye, by: (tourTime - a.at) / max(b.at - a.at, 1e-4))
            } else if let g = goal {
                eye = eye.moved(toward: g, by: 1 - exp(-dt / 0.35))
                if simd_distance(eye.p, g.p) < 0.01, abs(remainder(eye.yaw - g.yaw, 2 * .pi)) < 0.005 { goal = nil }
            }
        }

        @objc private func onLook(_ g: UIPanGestureRecognizer) {
            guard !following, let view else { return }
            tour = []
            goal = nil
            let d = g.translation(in: view)
            g.setTranslation(.zero, in: view)
            let k = Self.fovY / Float(max(view.bounds.height, 1))   // the room sticks to the finger
            eye.yaw += Float(d.x) * k
            eye.pitch = min(1.2, max(-1.2, eye.pitch + Float(d.y) * k))
        }

        @objc private func onPinch(_ g: UIPinchGestureRecognizer) {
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

        /// Walk to the spot on the floor that was tapped.
        @objc private func onTap(_ g: UITapGestureRecognizer) {
            guard !following, let view, view.bounds.height > 0 else { return }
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
            // Still camera, nothing to do: saves battery. The extra second lets the depth sort catch up.
            if drawn != eye { lastChange = now } else if now - lastChange > 1 { return }
            let size = view.drawableSize
            guard let renderer, renderer.isReadyToRender, size.width > 0, size.height > 0,
                  let drawable = view.currentDrawable, let buffer = queue?.makeCommandBuffer() else { return }
            let near: Float = 0.1, far: Float = 60
            let ys = 1 / tan(Self.fovY / 2), xs = ys * Float(size.height / size.width), zs = far / (near - far)
            let projection = simd_float4x4(columns: (SIMD4(xs, 0, 0, 0), SIMD4(0, ys, 0, 0),
                                                     SIMD4(0, 0, zs, -1), SIMD4(0, 0, zs * near, 0)))
            let viewport = SplatRenderer.ViewportDescriptor(
                viewport: MTLViewport(originX: 0, originY: 0, width: Double(size.width), height: Double(size.height), znear: 0, zfar: 1),
                projectionMatrix: projection, viewMatrix: eye.viewMatrix,
                screenSize: SIMD2(Int(size.width), Int(size.height)))
            let shown = (try? renderer.render(viewports: [viewport], colorTexture: drawable.texture, colorStoreAction: .store,
                                              depthTexture: nil, rasterizationRateMap: nil, renderTargetArrayLength: 0,
                                              accessTimeout: 0, sortTimeout: 0, to: buffer)) ?? false
            if shown {
                buffer.present(drawable)
                drawn = eye
            }
            buffer.commit()
        }
    }
}

/// Reads the 32-byte-per-splat file that robot_link/splat.py writes.
enum SplatFile {
    static let bytesPerSplat = 32

    enum Problem: Error { case empty }

    /// Splats are trained by blending plain sRGB values. MetalSplatter turns colours into linear light first,
    /// which looks washed out where many faint splats overlap. Storing each colour one gamma step
    /// brighter cancels that, so with a plain (non-sRGB) target the blend is the one it was trained with.
    static let colorTable: [Float] = (0..<256).map { i in
        let v = Float(i) / 255
        let s = v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055
        return (s - 0.5) / 0.28209479177387814
    }

    static func chunk(_ file: URL, device: MTLDevice) throws -> SplatChunk {
        let data = try Data(contentsOf: file, options: .mappedIfSafe)
        let n = data.count / bytesPerSplat
        guard n > 0 else { throw Problem.empty }
        let splats = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: n)
        let table = colorTable
        data.withUnsafeBytes { raw in
            for i in 0..<n {
                let o = i * bytesPerSplat
                func float(_ k: Int) -> Float { raw.loadUnaligned(fromByteOffset: o + 4 * k, as: Float.self) }
                func byte(_ k: Int) -> Int { Int(raw[o + 24 + k]) }
                func turn(_ k: Int) -> Float { Float(byte(4 + k)) - 128 }
                splats.append(EncodedSplatPoint(
                    position: SIMD3(float(0), float(1), float(2)),
                    colorSH0: SIMD3(table[byte(0)], table[byte(1)], table[byte(2)]),
                    opacity: Float(byte(3)) / 255,
                    scale: SIMD3(float(3), float(4), float(5)),
                    rotation: simd_quatf(ix: turn(1), iy: turn(2), iz: turn(3), r: turn(0)).normalized))
            }
        }
        return SplatChunk(splats: splats)
    }
}
