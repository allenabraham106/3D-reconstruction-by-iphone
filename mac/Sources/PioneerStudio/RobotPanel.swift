import SceneKit
import SwiftUI
import UniformTypeIdentifiers

/// The front of the app: the humanoid you're working with, and a place to bring your own.
struct RobotPanel: View {
    @ObservedObject var studio: Studio
    var picture = false
    @State private var choosing = false
    @State private var dropping = false

    private static let kinds: [UTType] = [UTType(filenameExtension: "urdf") ?? .data, .xml, .zip, .folder]

    var body: some View {
        VStack(spacing: 0) {
            stage
            VStack(spacing: 14) {
                if let r = studio.robot { title(r) }
                if studio.robots.count > 1 { chips }
                Button { choosing = true } label: { Label("Add your humanoid…", systemImage: "plus") }
                    .buttonStyle(StudioButton(solid: true, wide: true))
                    .disabled(studio.isAddingRobot || studio.server != .running)
                Text("Choose or drop a URDF, or a folder or .zip with its meshes.")
                    .font(.system(size: 11.5)).foregroundStyle(Look.ink2)
                if let m = studio.robotMessage {
                    Text(m).font(.callout).foregroundStyle(Look.bad).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 28)
            .padding(.bottom, 24)
        }
        .background {
            RadialGradient(colors: [Look.glow, Look.wall], center: UnitPoint(x: 0.5, y: 0.36), startRadius: 20, endRadius: 460)
                .ignoresSafeArea()
        }
        .overlay { if dropping { Rectangle().strokeBorder(Look.accent, lineWidth: 3).ignoresSafeArea() } }
        .fileImporter(isPresented: $choosing, allowedContentTypes: Self.kinds) { result in
            if case .success(let file) = result { Task { await studio.addRobot(file) } }
        }
        .dropDestination(for: URL.self) { files, _ in
            guard let file = files.first, !studio.isAddingRobot else { return false }
            Task { await studio.addRobot(file) }
            return true
        } isTargeted: { dropping = $0 }
    }

    private func title(_ r: Studio.Robot) -> some View {
        VStack(spacing: 5) {
            Text(r.name).font(.system(size: 30, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.5)
            Text(String(format: "%.2f m tall · %d joints", r.height, r.joints)).font(.callout).foregroundStyle(Look.ink2)
            if !r.walks {
                Text("Its legs weren't recognised, so it glides instead of walking.").font(.callout).foregroundStyle(Look.ink2)
                    .multilineTextAlignment(.center)
            }
            if !r.builtin { own(r) }
        }
    }

    private var stage: some View {
        ZStack {
            if let model = studio.robotModel {
                if picture, let still = RobotStage.still(model, size: CGSize(width: 380, height: 440)) {
                    Image(nsImage: still)
                } else if !picture {
                    RobotStage(model: model).id(studio.robotKey)
                }
            }
            if studio.isAddingRobot {
                VStack(spacing: 10) {
                    ProgressView()
                    Text("Reading your robot…").font(.callout)
                }
                .padding(20)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
            }
        }
        .frame(maxWidth: .infinity, minHeight: 240, maxHeight: .infinity)
    }

    /// Every robot, one click each.
    private var chips: some View {
        LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible())], spacing: 8) {
            ForEach(studio.robots) { r in
                Button { Task { await studio.useRobot(r) } } label: { chip(r) }
                    .buttonStyle(.plain)
                    .help(r.name)
            }
        }
    }

    private func chip(_ r: Studio.Robot) -> some View {
        let on = r.id == studio.robot?.id
        return HStack(spacing: 6) {
            Image(systemName: on ? "checkmark.circle.fill" : "circle").foregroundStyle(on ? Look.accent : Look.ink2)
            Text(r.name).lineLimit(1).truncationMode(.middle)
            Spacer(minLength: 0)
        }
        .font(.callout)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(Look.card.opacity(on ? 1 : 0.5), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(on ? Look.accent : Look.line, lineWidth: 1))
        .contentShape(Rectangle())
    }

    private func own(_ r: Studio.Robot) -> some View {
        HStack(spacing: 14) {
            Button("Turn it") { Task { await studio.turnRobot(r) } }
                .help("It should face the arrow on the floor. Each click is a quarter turn.")
            Button("Remove") { Task { await studio.removeRobot(r) } }
                .help("Takes it out of Pioneer Studio. Your URDF stays where it is.")
        }
        .buttonStyle(.plain)
        .font(.callout.weight(.medium))
        .foregroundStyle(Look.accent)
        .padding(.top, 2)
    }
}

/// The robot on a turntable, taking a few steps now and then. Drag to look around it.
struct RobotStage: NSViewRepresentable {
    let model: RobotModel

    func makeNSView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = Self.scene(model, turning: true)
        v.backgroundColor = .clear
        v.antialiasingMode = .multisampling4X
        v.allowsCameraControl = true
        v.defaultCameraController.interactionMode = .orbitTurntable
        v.defaultCameraController.target = SCNVector3(0, Self.size(model) * 0.5, 0)
        let steps = SCNAction.run { [weak model] _ in
            DispatchQueue.main.async { model?.walk(duration: 5.5) }
        }
        v.scene?.rootNode.runAction(.repeatForever(.sequence([.wait(duration: 1), steps, .wait(duration: 9)])))
        return v
    }

    func updateNSView(_ v: SCNView, context: Context) {}

    static func size(_ model: RobotModel) -> CGFloat {
        let box = model.node.boundingBox
        return max(0.3, CGFloat(box.max.y))
    }

    static func scene(_ model: RobotModel, turning: Bool) -> SCNScene {
        let s = SCNScene(), h = size(model)
        s.background.contents = NSColor.clear
        model.node.removeFromParentNode()
        let table = SCNNode()                                    // the robot faces +x; the camera looks along -z
        table.addChildNode(model.node)
        table.eulerAngles.y = -.pi / 2 + 0.45
        table.addChildNode(arrow(h))
        s.rootNode.addChildNode(table)
        if turning { table.runAction(.repeatForever(.rotateBy(x: 0, y: 2 * .pi, z: 0, duration: 24))) }

        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.fieldOfView = 26
        camera.camera?.zNear = 0.05
        camera.position = SCNVector3(0, h * 0.72, h * 2.5)
        camera.look(at: SCNVector3(0, h * 0.49, 0))
        s.rootNode.addChildNode(camera)

        func light(_ type: SCNLight.LightType, _ intensity: CGFloat, _ at: SCNVector3) {
            let n = SCNNode()
            n.light = SCNLight()
            n.light?.type = type
            n.light?.intensity = intensity
            n.position = at
            n.look(at: SCNVector3(0, 0, 0))
            s.rootNode.addChildNode(n)
        }
        light(.ambient, 450, SCNVector3(0, 3, 0))
        light(.directional, 900, SCNVector3(2, 4, 3))
        light(.directional, 350, SCNVector3(-3, 2, -2))
        return s
    }

    /// A disc under the feet with an arrow for forward, so a robot facing the wrong way is easy to spot.
    private static func arrow(_ h: CGFloat) -> SCNNode {
        let disc = SCNNode(geometry: SCNCylinder(radius: h * 0.27, height: 0.004))
        disc.geometry?.firstMaterial?.lightingModel = .constant
        disc.geometry?.firstMaterial?.diffuse.contents = NSColor.systemBlue.withAlphaComponent(0.22)
        disc.position.y = -0.004
        let path = NSBezierPath()
        path.move(to: NSPoint(x: h * 0.25, y: 0))
        path.line(to: NSPoint(x: h * 0.15, y: h * 0.07))
        path.line(to: NSPoint(x: h * 0.15, y: -h * 0.07))
        path.close()
        let tip = SCNNode(geometry: SCNShape(path: path, extrusionDepth: 0.002))
        tip.geometry?.firstMaterial?.lightingModel = .constant
        tip.geometry?.firstMaterial?.diffuse.contents = NSColor.systemBlue
        tip.geometry?.firstMaterial?.isDoubleSided = true
        tip.eulerAngles.x = -.pi / 2
        tip.position.y = 0.005
        disc.addChildNode(tip)
        return disc
    }

    /// One picture of it, for the app's own screenshot.
    static func still(_ model: RobotModel, size: CGSize) -> NSImage? {
        let r = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        r.scene = scene(model, turning: false)
        r.pointOfView = r.scene?.rootNode.childNodes.first { $0.camera != nil }
        let big = r.snapshot(atTime: 0, with: CGSize(width: size.width * 2, height: size.height * 2), antialiasingMode: .multisampling4X)
        big.size = size
        return big
    }
}
