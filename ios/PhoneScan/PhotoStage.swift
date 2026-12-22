import Metal
import SceneKit
import UIKit
import simd

/// The scan's surfaces from the robot link (`/map/occluder`), simplified; never seen, only used to
/// hide the robot behind furniture and to keep walls out of the chase camera's way.
struct Occluder {
    var points: [SIMD3<Float>] = []
    var indices: [UInt32] = []
    /// 10 cm floor cells with something at chest height: walls, doors, tall shelves.
    private var tall: Set<SIMD2<Int32>> = []

    init?(_ data: Data) {
        guard data.count >= 8 else { return nil }
        let ok: Bool = data.withUnsafeBytes { raw in
            let nv = Int(raw.loadUnaligned(as: UInt32.self)), nt = Int(raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
            guard raw.count == 8 + 12 * nv + 12 * nt, nv > 0, nt > 0 else { return false }
            points.reserveCapacity(nv)
            for i in 0..<nv {
                let o = 8 + 12 * i
                points.append(SIMD3(raw.loadUnaligned(fromByteOffset: o, as: Float.self),
                                    raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                                    raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self)))
            }
            indices.reserveCapacity(3 * nt)
            for i in 0..<(3 * nt) {
                let k = raw.loadUnaligned(fromByteOffset: 8 + 12 * nv + 4 * i, as: UInt32.self)
                guard k < UInt32(nv) else { return false }
                indices.append(k)
            }
            return true
        }
        guard ok else { return nil }
        for p in points where p.z > 1.05 && p.z < 1.45 { tall.insert(Self.cell(SIMD2(p.x, p.y))) }
    }

    private static func cell(_ p: SIMD2<Float>) -> SIMD2<Int32> {
        SIMD2(Int32((p.x / 0.1).rounded(.down)), Int32((p.y / 0.1).rounded(.down)))
    }

    /// Whether something tall stands between the camera and the robot.
    func blocks(_ eye: SIMD2<Float>, _ robot: SIMD2<Float>) -> Bool {
        let d = simd_distance(eye, robot)
        var hits = 0, s: Float = 0.1
        while s < d - 0.35 {
            if tall.contains(Self.cell(eye + (robot - eye) * (s / d))) { hits += 1 }
            s += 0.05
        }
        return hits >= 2
    }
}

/// Draws the humanoid over a finished splat frame. SceneKit draws the scan's surfaces first, into
/// the depth buffer only, so whatever stands in front of the robot hides it.
@MainActor
final class PhotoStage {
    static let near: Double = 0.1, far: Double = 60

    private let device: MTLDevice
    private let renderer: SCNRenderer
    private let scene = SCNScene()
    private let cameraNode = SCNNode()
    private let occluderNode = SCNNode(), upperOccluderNode = SCNNode()
    private let shadowNode = SCNNode()
    private var model: RobotModel?
    private var robotNode = SCNNode()
    private var modelID: String?
    private var depth: MTLTexture?

    init(device: MTLDevice, fovY: Float) {
        self.device = device
        renderer = SCNRenderer(device: device, options: nil)
        renderer.scene = scene
        renderer.pointOfView = cameraNode
        renderer.usesReverseZ = false            // matches the depth clear value below
        let cam = SCNCamera()
        cam.projectionDirection = .vertical
        cam.fieldOfView = CGFloat(fovY * 180 / .pi)
        cam.zNear = Self.near
        cam.zFar = Self.far
        cameraNode.camera = cam

        let ambient = SCNNode()                  // warm indoor light, a little under white so it sits in the photo
        ambient.light = SCNLight()
        ambient.light!.type = .ambient
        ambient.light!.intensity = 620
        ambient.light!.color = UIColor(red: 1, green: 0.95, blue: 0.88, alpha: 1)
        let lamp = SCNNode()
        lamp.light = SCNLight()
        lamp.light!.type = .directional
        lamp.light!.intensity = 520
        lamp.light!.color = UIColor(red: 1, green: 0.96, blue: 0.9, alpha: 1)
        lamp.eulerAngles = SCNVector3(-Float.pi / 2.6, Float.pi / 5, 0)

        let disc = SCNPlane(width: 1.0, height: 1.0)
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = Self.shadowImage()
        m.writesToDepthBuffer = false
        disc.materials = [m]
        shadowNode.geometry = disc
        shadowNode.eulerAngles = SCNVector3(-Float.pi / 2, 0, 0)
        [cameraNode, ambient, lamp, occluderNode, upperOccluderNode, shadowNode, robotNode].forEach(scene.rootNode.addChildNode)
    }

    func setOccluder(_ o: Occluder?) {
        occluderNode.geometry = nil
        upperOccluderNode.geometry = nil
        guard let o else { return }
        var low: [UInt32] = [], high: [UInt32] = []
        for i in stride(from: 0, to: o.indices.count - 2, by: 3) {
            let t = o.indices[i..<(i + 3)]
            if t.allSatisfy({ o.points[Int($0)].z < SplatFile.cut }) { low += t } else { high += t }
        }
        let vertices = SCNGeometrySource(vertices: o.points.map(scenePoint))
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.colorBufferWriteMask = []              // depth only
        m.isDoubleSided = true
        for (node, indices) in [(occluderNode, low), (upperOccluderNode, high)] where !indices.isEmpty {
            let geo = SCNGeometry(sources: [vertices], elements: [SCNGeometryElement(indices: indices, primitiveType: .triangles)])
            geo.materials = [m]
            node.geometry = geo
            node.renderingOrder = -10
        }
    }

    /// Matches the splat with its top cut off, seen from above.
    func openTop(_ open: Bool) { upperOccluderNode.isHidden = open }

    /// The connected robot's own model, or the built-in Pioneer.
    func setRobot(_ sent: (id: String, data: Data)?) {
        let id = sent?.id ?? "builtin"
        guard id != modelID else { return }
        modelID = id
        guard let next = sent.flatMap({ RobotModel.load(data: $0.data) }) ?? RobotModel.load() else { return }
        robotNode.removeFromParentNode()
        model = next
        robotNode = next.node
        scene.rootNode.addChildNode(robotNode)
    }

    /// Poses the robot on the floor. `phase` runs with the distance walked, `amount` is 0 standing, 1 walking.
    func pose(at p: SIMD2<Float>, yaw: Float, phase: Float, amount: Float) {
        robotNode.position = SCNVector3(p.x, 0, -p.y)
        robotNode.eulerAngles = SCNVector3(0, yaw, 0)
        shadowNode.position = SCNVector3(p.x, 0.012, -p.y)
        model?.stride(phase: phase, amount: amount)
    }

    /// Adds the robot to `target`, which already holds the splat, in the same command buffer.
    func draw(eye: PhotoView.Eye, into target: MTLTexture, buffer: MTLCommandBuffer) {
        // SceneKit works in linear light and needs an sRGB target; same pixels, seen that way.
        guard let color = target.makeTextureView(pixelFormat: .bgra8Unorm_srgb) else { return }
        if depth?.width != target.width || depth?.height != target.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: target.width,
                                                             height: target.height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = .private
            depth = device.makeTexture(descriptor: d)
        }
        guard let depth else { return }
        let r = sceneAxes(eye.right), u = sceneAxes(eye.up), b = -sceneAxes(eye.forward), p = sceneAxes(eye.p)
        cameraNode.simdTransform = simd_float4x4(columns: (SIMD4(r, 0), SIMD4(u, 0), SIMD4(b, 0), SIMD4(p, 1)))
        SCNTransaction.flush()
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        renderer.render(atTime: CACurrentMediaTime(), viewport: CGRect(x: 0, y: 0, width: target.width, height: target.height),
                        commandBuffer: buffer, passDescriptor: pass)
    }

    /// Map axes (z up) -> SceneKit axes (y up).
    private func sceneAxes(_ v: SIMD3<Float>) -> SIMD3<Float> { SIMD3(v.x, v.z, -v.y) }

    /// A soft dark blob, so the feet meet the floor.
    private static func shadowImage() -> UIImage {
        let size = CGSize(width: 128, height: 128)
        let format = UIGraphicsImageRendererFormat()
        format.opaque = false
        format.scale = 1
        return UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            let stops = [0, 0.35, 0.7, 1].map { CGFloat($0) }
            let colors = [0.6, 0.38, 0.1, 0].map { UIColor(white: 0, alpha: $0).cgColor }
            guard let g = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors as CFArray, locations: stops) else { return }
            let c = CGPoint(x: 64, y: 64)
            ctx.cgContext.drawRadialGradient(g, startCenter: c, startRadius: 0, endCenter: c, endRadius: 64, options: [])
        }
    }
}
