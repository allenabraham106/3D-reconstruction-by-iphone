import SceneKit
import SwiftUI
import UIKit
import simd

/// A coloured point cloud in the robot map frame (metres, Z up, floor at Z = 0).
struct PointCloud {
    var points: [SIMD3<Float>]
    var colors: [SIMD3<Float>]   // 0...1

    /// Parses the binary PLY served by robot_link (`float x y z, uchar r g b` per vertex).
    static func parsePLY(_ data: Data) -> PointCloud? {
        guard let marker = "end_header\n".data(using: .ascii),
              let range = data.range(of: marker),
              let header = String(data: data[..<range.lowerBound], encoding: .ascii),
              let line = header.split(separator: "\n").first(where: { $0.hasPrefix("element vertex") }),
              let n = Int(line.split(separator: " ").last ?? "")
        else { return nil }
        let start = range.upperBound
        let stride = 15
        guard data.count - start >= n * stride else { return nil }
        var pts = [SIMD3<Float>](); pts.reserveCapacity(n)
        var cols = [SIMD3<Float>](); cols.reserveCapacity(n)
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: start)
            for i in 0..<n {
                let p = base.advanced(by: i * stride)
                let x = p.loadUnaligned(as: Float.self)
                let y = p.advanced(by: 4).loadUnaligned(as: Float.self)
                let z = p.advanced(by: 8).loadUnaligned(as: Float.self)
                let r = p.advanced(by: 12).load(as: UInt8.self)
                let g = p.advanced(by: 13).load(as: UInt8.self)
                let b = p.advanced(by: 14).load(as: UInt8.self)
                pts.append(SIMD3(x, y, z))
                cols.append(SIMD3(Float(r), Float(g), Float(b)) / 255)
            }
        }
        return PointCloud(points: pts, colors: cols)
    }
}

/// Where a person can stand: seen floor at least `clearance` from walls and furniture, from the
/// nav2 floor map. Used to keep Pioneer out of the couch when following the phone.
struct FreeSpace {
    let grid: RobotLink.Grid
    private let ok: [Bool]       // row 0 = max y, like occupancy.pgm

    /// `image` is the app's "mono" occupancy PNG: free ≈ 232, occupied ≈ 36, unknown ≈ 178 (grey).
    init?(image: UIImage, grid: RobotLink.Grid, clearance: Double = 0.15) {
        guard let cg = image.cgImage, grid.width > 0, grid.height > 0 else { return nil }
        let w = grid.width, h = grid.height
        var px = [UInt8](repeating: 0, count: w * h)
        guard let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return nil }
        ctx.interpolationQuality = .none
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))   // nearest-neighbour back to one pixel per cell
        let free = px.map { $0 > 205 }
        let r = max(0, Int((clearance / grid.resolution).rounded()))
        var ok = [Bool](repeating: false, count: w * h)
        for row in 0..<h {
            for col in 0..<w where free[row * w + col] {
                var clear = true
                outer: for dr in -r...r {
                    for dc in -r...r where dr * dr + dc * dc <= r * r {
                        let rr = row + dr, cc = col + dc
                        if rr < 0 || rr >= h || cc < 0 || cc >= w || !free[rr * w + cc] { clear = false; break outer }
                    }
                }
                ok[row * w + col] = clear
            }
        }
        self.grid = grid
        self.ok = ok
    }

    /// `p` if it's free, else the nearest free spot within `reach` metres, else nil.
    func nearestFree(_ p: SIMD2<Float>, reach: Float = 1.0) -> SIMD2<Float>? {
        let res = Float(grid.resolution), ox = Float(grid.origin[0]), oy = Float(grid.origin[1])
        let col = Int(((p.x - ox) / res).rounded(.down)), row = grid.height - 1 - Int(((p.y - oy) / res).rounded(.down))
        func free(_ r: Int, _ c: Int) -> Bool { r >= 0 && r < grid.height && c >= 0 && c < grid.width && ok[r * grid.width + c] }
        if free(row, col) { return p }
        let maxRing = Int(reach / res)
        guard maxRing > 0 else { return nil }
        for ring in 1...maxRing {
            var best: (d: Int, r: Int, c: Int)?
            for dr in -ring...ring {
                for dc in -ring...ring where max(abs(dr), abs(dc)) == ring && free(row + dr, col + dc) {
                    let d = dr * dr + dc * dc
                    if best == nil || d < best!.d { best = (d, row + dr, col + dc) }
                }
            }
            if let b = best {
                return SIMD2(ox + (Float(b.c) + 0.5) * res, oy + (Float(grid.height - 1 - b.r) + 0.5) * res)
            }
        }
        return nil
    }

    /// Where someone standing at `from` ends up heading for `p`: `p` if it's free, else the spot closest to it
    /// that can be walked to from here. The nearest free floor alone could be on the far side of a couch.
    func step(from: SIMD2<Float>?, toward p: SIMD2<Float>, reach: Float = 1.0) -> SIMD2<Float>? {
        let res = Float(grid.resolution), ox = Float(grid.origin[0]), oy = Float(grid.origin[1]), w = grid.width
        func cell(_ q: SIMD2<Float>) -> Int? {
            let c = Int(((q.x - ox) / res).rounded(.down)), r = grid.height - 1 - Int(((q.y - oy) / res).rounded(.down))
            return r >= 0 && r < grid.height && c >= 0 && c < w ? r * w + c : nil
        }
        func center(_ i: Int) -> SIMD2<Float> {
            SIMD2(ox + (Float(i % w) + 0.5) * res, oy + (Float(grid.height - 1 - i / w) + 0.5) * res)
        }
        if let i = cell(p), ok[i] { return p }
        guard let from, simd_distance(from, p) < 2, let start = nearestFree(from, reach: 0.15).flatMap(cell), ok[start] else {
            return nearestFree(p, reach: reach)
        }
        let limit = simd_distance(from, p) + 0.5       // no long way round
        var seen = Set([start]), queue = [start], next = 0
        var best = start, bestDistance = simd_distance(center(start), p)
        while next < queue.count {
            let i = queue[next]
            next += 1
            let d = simd_distance(center(i), p)
            if d < bestDistance { (best, bestDistance) = (i, d) }
            let c = i % w
            for (j, inside) in [(i - 1, c > 0), (i + 1, c < w - 1), (i - w, i >= w), (i + w, i + w < ok.count)]
            where inside && ok[j] && simd_distance(center(j), from) < limit && seen.insert(j).inserted {
                queue.append(j)
            }
        }
        return bestDistance <= reach ? center(best) : nil
    }
}

/// One-shot camera moves, triggered from the round buttons.
struct MapCommand: Equatable {
    enum Kind { case recenter, topDown, locateRobot, flyThrough }
    let kind: Kind
    let id = UUID()
}

/// Map frame (x, y, z-up) -> SceneKit (x, y-up, z toward viewer).
@inline(__always) func scenePoint(_ p: SIMD3<Float>) -> SCNVector3 { SCNVector3(p.x, p.z, -p.y) }

struct Map3DView: UIViewRepresentable {
    let cloud: PointCloud
    var path: [SIMD3<Float>]
    var robot: RobotLink.Pose?
    var phone: RobotLink.Pose?
    /// This phone, live (follow me): Pioneer stands here and turns with the phone.
    var you: PhoneFollow.MapPose?
    /// Keeps Pioneer on open floor while following (nil: no floor map, place it as is).
    var free: FreeSpace?
    var command: MapCommand?
    /// The connected robot's own model (id, .robot bytes); nil draws the built-in Pioneer.
    var robotModel: (id: String, data: Data)?

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.inertiaEnabled = true
        view.defaultCameraController.maximumVerticalAngle = 89
        view.defaultCameraController.minimumVerticalAngle = 5
        view.scene = context.coordinator.scene
        view.pointOfView = context.coordinator.cameraNode
        context.coordinator.view = view
        context.coordinator.setCloud(cloud)
        context.coordinator.setPath(path)
        context.coordinator.recenter(animated: false)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let c = context.coordinator
        if c.cloudCount != cloud.points.count { c.setCloud(cloud); c.recenter(animated: false) }
        if c.pathCount != path.count { c.setPath(path) }
        if c.modelID != (robotModel?.id ?? "builtin") { c.setRobot(robotModel) }
        if let you { c.follow(you, free: free) } else { c.place(robot: robot, phone: phone) }
        if let command, command != c.lastCommand {
            c.lastCommand = command
            c.run(command.kind)
        }
    }

    final class Coordinator {
        let scene = SCNScene()
        let cameraNode = SCNNode()
        let cloudNode = SCNNode()
        let pathNode = SCNNode()
        var pioneer = RobotModel.load()
        lazy var robotNode: SCNNode = pioneer?.node ?? Coordinator.makePioneer()
        var modelID = "builtin"
        let phoneNode = Coordinator.makePhone()
        let youRing = Coordinator.makeYouRing()
        var following = false
        weak var view: SCNView?
        var cloudCount = -1
        var pathCount = -1
        var lastCommand: MapCommand?
        var centre = SCNVector3Zero
        var radius: Float = 3
        var flyPath: [SCNVector3] = []

        init() {
            let cam = SCNCamera()
            cam.fieldOfView = 38
            cam.zNear = 0.05
            cam.zFar = 200
            cameraNode.camera = cam
            scene.rootNode.addChildNode(cameraNode)
            scene.rootNode.addChildNode(cloudNode)
            scene.rootNode.addChildNode(pathNode)
            robotNode.isHidden = true
            phoneNode.isHidden = true
            scene.rootNode.addChildNode(robotNode)
            scene.rootNode.addChildNode(phoneNode)
            youRing.isHidden = true
            scene.rootNode.addChildNode(youRing)
            let light = SCNNode()
            light.light = SCNLight()
            light.light!.type = .ambient
            light.light!.intensity = 900
            scene.rootNode.addChildNode(light)
            let sun = SCNNode()
            sun.light = SCNLight()
            sun.light!.type = .directional
            sun.light!.intensity = 500
            sun.eulerAngles = SCNVector3(-Float.pi / 3, Float.pi / 5, 0)
            scene.rootNode.addChildNode(sun)
        }

        // MARK: Content

        func setCloud(_ cloud: PointCloud) {
            cloudCount = cloud.points.count
            cloudNode.geometry = nil
            guard !cloud.points.isEmpty else { return }
            let verts = cloud.points.map(scenePoint)
            let vsrc = SCNGeometrySource(vertices: verts)
            let colorData = cloud.colors.withUnsafeBufferPointer { buf -> Data in
                var flat = [Float](); flat.reserveCapacity(buf.count * 3)
                for c in buf { flat.append(c.x); flat.append(c.y); flat.append(c.z) }
                return flat.withUnsafeBufferPointer { Data(buffer: $0) }
            }
            let csrc = SCNGeometrySource(data: colorData, semantic: .color, vectorCount: verts.count,
                                         usesFloatComponents: true, componentsPerVector: 3,
                                         bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                         dataStride: MemoryLayout<Float>.size * 3)
            let indices = (0..<UInt32(verts.count)).map { $0 }
            let element = SCNGeometryElement(indices: indices, primitiveType: .point)
            element.pointSize = 0.03
            element.minimumPointScreenSpaceRadius = 1.5
            element.maximumPointScreenSpaceRadius = 9
            let geo = SCNGeometry(sources: [vsrc, csrc], elements: [element])
            let m = SCNMaterial()
            m.lightingModel = .constant
            m.diffuse.contents = UIColor.white
            geo.materials = [m]
            cloudNode.geometry = geo

            // frame the floor: centre and size from the points' spread
            let xs = cloud.points.map(\.x).sorted(), ys = cloud.points.map(\.y).sorted()
            let lo = SIMD2(xs[xs.count / 50], ys[ys.count / 50])
            let hi = SIMD2(xs[xs.count * 49 / 50], ys[ys.count * 49 / 50])
            let mid = (lo + hi) / 2
            centre = scenePoint(SIMD3(mid.x, mid.y, 0.3))
            radius = max(1.5, simd_length(hi - lo) / 2)
        }

        func setPath(_ path: [SIMD3<Float>]) {
            pathCount = path.count
            pathNode.geometry = Coordinator.ribbon(path.map { SIMD2($0.x, $0.y) }, width: 0.11)
            flyPath = path.map { scenePoint($0) }
        }

        func place(robot: RobotLink.Pose?, phone: RobotLink.Pose?) {
            if following { following = false; youRing.isHidden = true; robotNode.isHidden = true }
            func put(_ node: SCNNode, _ pose: RobotLink.Pose?, height: Float?, walk: Bool = false) {
                guard let pose, pose.ok else { node.isHidden = true; return }
                let target = SCNVector3(Float(pose.x), height ?? Float(pose.z), Float(-pose.y))
                let wasHidden = node.isHidden
                node.isHidden = false
                let dx = target.x - node.position.x, dz = target.z - node.position.z
                let dist = (dx * dx + dz * dz).squareRoot()
                guard wasHidden || dist > 0.01 || abs(node.eulerAngles.y - Float(pose.yaw_deg) * .pi / 180) > 0.01 else { return }
                // walk to a new fix instead of teleporting (about 0.6 m/s, like a careful humanoid)
                let duration = wasHidden ? 0 : min(4.0, max(0.5, Double(dist) / 0.6))
                if walk && !wasHidden && dist > 0.05 { pioneer?.walk(duration: duration) }
                SCNTransaction.begin()
                SCNTransaction.animationDuration = duration
                node.position = target
                node.eulerAngles = SCNVector3(0, Float(pose.yaw_deg) * .pi / 180, 0)
                SCNTransaction.commit()
            }
            put(robotNode, robot, height: 0, walk: true)
            put(phoneNode, phone, height: nil)
        }

        /// Swaps in another team's humanoid (or back to the built-in Pioneer), keeping its place.
        /// Follow me: Pioneer stands where the phone is (feet on the floor) and faces where it looks.
        func follow(_ you: PhoneFollow.MapPose, free: FreeSpace?) {
            // The phone is held ~0.3 m in front of the body: stand Pioneer where the person is.
            var spot = SIMD2(you.x, you.y) - 0.3 * SIMD2(cos(you.yaw), sin(you.yaw))
            if let free {
                let from = robotNode.isHidden ? nil : SIMD2(robotNode.position.x, -robotNode.position.z)
                if let ok = free.step(from: from, toward: spot) { spot = ok }
                else if !robotNode.isHidden { spot = SIMD2(robotNode.position.x, -robotNode.position.z) }  // stay put
            }
            let target = SCNVector3(spot.x, 0, -spot.y)
            let first = !following || robotNode.isHidden
            following = true
            phoneNode.isHidden = true
            robotNode.isHidden = false
            youRing.isHidden = false
            let dx = target.x - robotNode.position.x, dz = target.z - robotNode.position.z
            let dist = (dx * dx + dz * dz).squareRoot()
            if !first && dist > 0.02 { pioneer?.walk(duration: 0.6) }   // ignored while a step is playing
            // turn the short way round
            var yaw = you.yaw
            let cur = robotNode.eulerAngles.y
            while yaw - cur > .pi { yaw -= 2 * .pi }
            while yaw - cur < -.pi { yaw += 2 * .pi }
            SCNTransaction.begin()
            SCNTransaction.animationDuration = first ? 0 : 0.12
            robotNode.position = target
            robotNode.eulerAngles = SCNVector3(0, yaw, 0)
            youRing.position = SCNVector3(target.x, 0.01, target.z)
            SCNTransaction.commit()
            if first { locateRobot() }
        }

        func setRobot(_ model: (id: String, data: Data)?) {
            let next = model.flatMap { RobotModel.load(data: $0.data) } ?? RobotModel.load()
            modelID = model?.id ?? "builtin"
            guard let next else { return }
            let old = robotNode
            next.node.position = old.position
            next.node.eulerAngles = old.eulerAngles
            next.node.isHidden = old.isHidden
            old.removeFromParentNode()
            pioneer = next
            robotNode = next.node
            scene.rootNode.addChildNode(robotNode)
        }

        // MARK: Camera moves

        func run(_ kind: MapCommand.Kind) {
            switch kind {
            case .recenter: recenter(animated: true)
            case .topDown: topDown()
            case .locateRobot: locateRobot()
            case .flyThrough: flyThrough()
            }
        }

        func recenter(animated: Bool) {
            let d = radius * 2.3
            move(to: SCNVector3(centre.x + d * 0.55, centre.y + d * 0.85, centre.z + d * 0.75),
                 lookAt: centre, animated: animated)
        }

        func topDown() {
            move(to: SCNVector3(centre.x, centre.y + radius * 3.2, centre.z + 0.001), lookAt: centre, animated: true)
        }

        func locateRobot() {
            guard !robotNode.isHidden else { recenter(animated: true); return }
            let p = robotNode.position
            move(to: SCNVector3(p.x + 1.6, p.y + 2.4, p.z + 2.0), lookAt: SCNVector3(p.x, 0.5, p.z), animated: true)
        }

        func flyThrough() {
            guard flyPath.count > 2 else { return }
            cameraNode.removeAllActions()
            let pts = stride(from: 0, to: flyPath.count, by: max(1, flyPath.count / 60)).map { flyPath[$0] }
            var actions: [SCNAction] = []
            for (i, p) in pts.enumerated() {
                let next = pts[min(i + 1, pts.count - 1)]
                let eye = SCNVector3(p.x, p.y + 0.15, p.z)
                actions.append(.group([
                    .move(to: eye, duration: 0.18),
                    .run { node in node.look(at: SCNVector3(next.x, next.y - 0.05, next.z)) },
                ]))
            }
            actions.append(.run { [weak self] _ in DispatchQueue.main.async { self?.recenter(animated: true) } })
            view?.pointOfView = cameraNode
            cameraNode.runAction(.sequence(actions))
        }

        private func move(to position: SCNVector3, lookAt target: SCNVector3, animated: Bool) {
            cameraNode.removeAllActions()
            view?.pointOfView = cameraNode
            SCNTransaction.begin()
            SCNTransaction.animationDuration = animated ? 0.7 : 0
            SCNTransaction.animationTimingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            cameraNode.position = position
            cameraNode.look(at: target)
            SCNTransaction.commit()
            view?.defaultCameraController.target = target
        }

        // MARK: Models

        /// A small Pioneer: white body, round white helmet with a dark visor facing +x.
        static func makePioneer() -> SCNNode {
            let root = SCNNode()
            let white = SCNMaterial(); white.diffuse.contents = UIColor(white: 0.97, alpha: 1); white.lightingModel = .physicallyBased; white.roughness.contents = 0.8
            let grey = SCNMaterial(); grey.diffuse.contents = UIColor(white: 0.35, alpha: 1)
            let black = SCNMaterial(); black.diffuse.contents = UIColor(white: 0.07, alpha: 1); black.lightingModel = .physicallyBased; black.roughness.contents = 0.25
            let body = SCNNode(geometry: SCNBox(width: 0.26, height: 0.46, length: 0.34, chamferRadius: 0.08))
            body.geometry?.materials = [white]; body.position = SCNVector3(0, 0.78, 0)
            let legs = SCNNode(geometry: SCNBox(width: 0.22, height: 0.52, length: 0.28, chamferRadius: 0.07))
            legs.geometry?.materials = [grey]; legs.position = SCNVector3(0, 0.27, 0)
            let head = SCNNode(geometry: SCNSphere(radius: 0.15))
            head.geometry?.materials = [white]; head.position = SCNVector3(0, 1.16, 0)
            let visor = SCNNode(geometry: SCNSphere(radius: 0.115))
            visor.geometry?.materials = [black]; visor.scale = SCNVector3(0.55, 0.8, 0.95); visor.position = SCNVector3(0.085, 1.14, 0)
            let shadow = SCNNode(geometry: SCNCylinder(radius: 0.24, height: 0.005))
            let sm = SCNMaterial(); sm.diffuse.contents = UIColor(white: 0, alpha: 0.18); sm.lightingModel = .constant
            shadow.geometry?.materials = [sm]; shadow.position = SCNVector3(0, 0.004, 0)
            [shadow, legs, body, head, visor].forEach(root.addChildNode)
            return root
        }

        /// The phone: a thin dark slab at camera height, screen facing back.
        static func makePhone() -> SCNNode {
            let node = SCNNode(geometry: SCNBox(width: 0.02, height: 0.16, length: 0.08, chamferRadius: 0.01))
            let m = SCNMaterial(); m.diffuse.contents = UIColor(white: 0.15, alpha: 1)
            node.geometry?.materials = [m]
            let ring = SCNNode(geometry: SCNTorus(ringRadius: 0.16, pipeRadius: 0.008))
            let rm = SCNMaterial(); rm.diffuse.contents = UIColor(Theme.ink2); rm.lightingModel = .constant
            ring.geometry?.materials = [rm]; ring.eulerAngles = SCNVector3(0, 0, Float.pi / 2)
            node.addChildNode(ring)
            return node
        }

        /// "You are here": a bright ring on the floor that slowly pulses.
        static func makeYouRing() -> SCNNode {
            let node = SCNNode()
            let m = SCNMaterial(); m.diffuse.contents = UIColor.systemBlue; m.lightingModel = .constant
            let disc = SCNNode(geometry: SCNCylinder(radius: 0.38, height: 0.004))
            let dm = SCNMaterial(); dm.diffuse.contents = UIColor.systemBlue.withAlphaComponent(0.22); dm.lightingModel = .constant
            disc.geometry?.materials = [dm]
            let ring = SCNNode(geometry: SCNTorus(ringRadius: 0.4, pipeRadius: 0.02))
            ring.geometry?.materials = [m]
            node.addChildNode(disc)
            node.addChildNode(ring)
            let pulse = SCNAction.sequence([.scale(to: 1.25, duration: 0.9), .scale(to: 1.0, duration: 0.9)])
            pulse.timingMode = .easeInEaseOut
            ring.runAction(.repeatForever(pulse))
            return node
        }

        /// Flat ribbon on the floor along a 2D path (map x, y).
        static func ribbon(_ pts: [SIMD2<Float>], width: Float) -> SCNGeometry? {
            guard pts.count > 1 else { return nil }
            var verts: [SCNVector3] = []
            var idx: [UInt32] = []
            for i in 0..<pts.count {
                let a = pts[max(0, i - 1)], b = pts[min(pts.count - 1, i + 1)]
                var d = b - a
                if simd_length(d) < 1e-5 { d = SIMD2(1, 0) }
                let n = simd_normalize(SIMD2(-d.y, d.x)) * width / 2
                let l = pts[i] + n, r = pts[i] - n
                verts.append(SCNVector3(l.x, 0.012, -l.y))
                verts.append(SCNVector3(r.x, 0.012, -r.y))
                if i > 0 {
                    let k = UInt32(i * 2)
                    idx += [k - 2, k - 1, k, k - 1, k + 1, k]
                }
            }
            let geo = SCNGeometry(sources: [SCNGeometrySource(vertices: verts)],
                                  elements: [SCNGeometryElement(indices: idx, primitiveType: .triangles)])
            let m = SCNMaterial()
            m.diffuse.contents = UIColor(Theme.trail)
            m.lightingModel = .constant
            m.isDoubleSided = true
            m.transparency = 0.92
            geo.materials = [m]
            return geo
        }
    }
}

/// The dotted "+" backdrop behind the 3D map.
struct MapBackdrop: View {
    var body: some View {
        Canvas { ctx, size in
            var y: CGFloat = 20
            while y < size.height {
                var x: CGFloat = 20
                while x < size.width {
                    var p = Path()
                    p.move(to: CGPoint(x: x - 3, y: y)); p.addLine(to: CGPoint(x: x + 3, y: y))
                    p.move(to: CGPoint(x: x, y: y - 3)); p.addLine(to: CGPoint(x: x, y: y + 3))
                    ctx.stroke(p, with: .color(Theme.line), lineWidth: 1)
                    x += 64
                }
                y += 64
            }
        }
        .background(Theme.paper)
    }
}
