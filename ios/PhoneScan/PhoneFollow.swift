import ARKit
import Foundation
import simd

/// "Follow me": one localization fix ties ARKit's own tracking to the robot map, then the phone's
/// position and heading in the map update every frame without asking the server again.
///
/// ARKit and the map are both gravity-aligned, so the tie is a turn about the vertical plus an
/// offset. We work in "map-like" ARKit coordinates: (x, -z) across the floor and y up, the same
/// swap the 3D view uses. A quiet re-fix every few seconds removes ARKit's slow drift.
@MainActor
final class PhoneFollow: ObservableObject {
    /// Where the phone is in the robot map: metres, z up, yaw = view direction CCW from +x (radians).
    struct MapPose: Equatable {
        var x: Float, y: Float, z: Float, yaw: Float
        /// Up (+) or down from level, radians.
        var pitch: Float
    }

    @Published private(set) var pose: MapPose?
    @Published private(set) var isFollowing = false
    @Published private(set) var isStarting = false
    /// Metres walked since following started.
    @Published private(set) var walked: Float = 0
    @Published private(set) var lastFixAge: TimeInterval = 0

    private struct Tie { var theta: Float; var t: SIMD2<Float>; var dz: Float }
    private var tie: Tie?
    private var loop: Task<Void, Never>?
    private var lastFix = Date.distantPast
    private var lastXY: SIMD2<Float>?
    private var lastYaw: Float = 0
    private weak var capture: CaptureManager?
    private var refixing = false

    /// Fixes the phone once, then keeps the pose live until `stop()`.
    func start(robot: RobotLink, url: String, capture: CaptureManager) async {
        guard !isStarting else { return }
        isStarting = true
        defer { isStarting = false }
        self.capture = capture
        stopLoop()
        guard let grab = await capture.grabLocalizationFrame(keepRunning: true) else {
            robot.error = "The camera didn't start. If you turned off camera access, turn it back on in Settings."
            capture.pauseSession()
            return
        }
        guard let fix = await robot.localizePhone(url, snapshot: grab.snap), fix.ok else {
            capture.pauseSession()
            isFollowing = false
            return
        }
        setTie(fix: fix, at: grab.transform)
        walked = 0
        lastXY = nil
        isFollowing = true
        loop = Task { [weak self] in await self?.run(robot: robot, url: url) }
    }

    /// Stops tracking but keeps the last pose, so the map still shows where you are.
    func stop() {
        stopLoop()
        if isFollowing { capture?.pauseSession() }
        isFollowing = false
        tie = nil
    }

    /// Forgets the last pose too (another map was loaded).
    func clear() { stop(); pose = nil }

    private func stopLoop() { loop?.cancel(); loop = nil }

    // MARK: Tracking

    private func run(robot: RobotLink, url: String) async {
        refixing = false
        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(66))   // ~15 Hz is plenty for the map
            guard let capture, let frame = capture.session.currentFrame, let tie else { continue }
            if let p = mapPose(frame.camera.transform, tie) {
                if let last = lastXY { walked += simd_distance(last, SIMD2(p.x, p.y)) }
                lastXY = SIMD2(p.x, p.y)
                pose = p
            }
            lastFixAge = Date().timeIntervalSince(lastFix)
            // Quiet re-fix against drift: tracking good, phone not swinging around, every ~6 s.
            if !refixing, lastFixAge > 6, case .normal = frame.camera.trackingState,
               let snap = capture.snapshotForLocalization() {
                refixing = true
                let transform = frame.camera.transform
                Task { [weak self] in
                    if let fix = await robot.localizePhone(url, snapshot: snap, quiet: true), fix.ok, fix.inliers >= 40 {
                        self?.refine(fix: fix, at: transform)
                    } else {
                        self?.lastFix = Date().addingTimeInterval(-3)   // try again in ~3 s
                    }
                    self?.refixing = false
                }
            }
        }
    }

    /// Accepts a re-fix unless it jumps implausibly far from where tracking says we are.
    private func refine(fix: RobotLink.Pose, at transform: simd_float4x4) {
        guard let tie, let now = mapPose(transform, tie) else { setTie(fix: fix, at: transform); return }
        let jump = simd_distance(SIMD2(now.x, now.y), SIMD2(Float(fix.x), Float(fix.y)))
        if jump < 1.5 { setTie(fix: fix, at: transform) } else { lastFix = Date() }
    }

    private func setTie(fix: RobotLink.Pose, at T: simd_float4x4) {
        let a = SIMD3(T.columns.3.x, T.columns.3.y, T.columns.3.z)
        let yawAR = heading(T) ?? 0
        let theta = Float(fix.yaw_deg) * .pi / 180 - yawAR
        let p2 = SIMD2(a.x, -a.z)
        let t = SIMD2(Float(fix.x), Float(fix.y)) - rotate(p2, theta)
        tie = Tie(theta: theta, t: t, dz: Float(fix.z) - a.y)
        lastFix = Date()
        if let tie, let p = mapPose(T, tie) { pose = p }
    }

    private func mapPose(_ T: simd_float4x4, _ tie: Tie) -> MapPose? {
        let a = SIMD3(T.columns.3.x, T.columns.3.y, T.columns.3.z)
        let xy = rotate(SIMD2(a.x, -a.z), tie.theta) + tie.t
        if let h = heading(T) { lastYaw = h + tie.theta }
        return MapPose(x: xy.x, y: xy.y, z: a.y + tie.dz, yaw: lastYaw,
                       pitch: asin(min(1, max(-1, -T.columns.2.y))))
    }

    /// Heading of the camera's view direction across the floor, or nil when it points almost
    /// straight up or down (keep the previous heading then).
    private func heading(_ T: simd_float4x4) -> Float? {
        let f = -SIMD3(T.columns.2.x, T.columns.2.y, T.columns.2.z)   // ARKit cameras look down -z
        let f2 = SIMD2(f.x, -f.z)
        guard simd_length(f2) > 0.25 else { return nil }
        return atan2(f2.y, f2.x)
    }

    private func rotate(_ v: SIMD2<Float>, _ a: Float) -> SIMD2<Float> {
        SIMD2(cos(a) * v.x - sin(a) * v.y, sin(a) * v.x + cos(a) * v.y)
    }
}
