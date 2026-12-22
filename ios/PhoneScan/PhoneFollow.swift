import ARKit
import Foundation
import simd

/// "Follow me": one localization fix ties ARKit's own tracking to the robot map, then the phone's
/// position and heading in the map update every frame without asking the server again.
///
/// A quiet re-fix every few seconds removes ARKit's slow drift; `MapTie` decides which fixes to believe.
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

    private var tie = MapTie()
    private var lastAR: (pose: MapTie.Pose, time: TimeInterval)?
    /// What became of the last fix, for the robot link's follow log.
    private var lastOutcome = ""
    private var loop: Task<Void, Never>?
    private var lastFix = Date.distantPast
    private var lastXY: SIMD2<Float>?
    private var lastYaw: Float = 0
    private weak var capture: CaptureManager?
    private var refixing = false
    /// How often ARKit's world has jumped; a photo from before a jump is no use after it.
    private var slips = 0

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
        let before = pose
        guard let fix = await robot.localizePhone(url, snapshot: grab.snap, fresh: true), fix.ok else {
            capture.pauseSession()
            isFollowing = false
            return
        }
        tie = MapTie()
        lastAR = nil
        pose = nil
        take(fix, at: grab.transform)
        guard pose != nil else {   // the photo was matched to the wrong place
            robot.error = "That view was hard to place. Point the phone at furniture or shelves and try again."
            capture.pauseSession()
            isFollowing = false
            pose = before
            return
        }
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
        tie = MapTie()
        lastAR = nil
    }

    /// Forgets the last pose too (another map was loaded).
    func clear() { stop(); pose = nil }

    private func stopLoop() { loop?.cancel(); loop = nil }

    // MARK: Tracking

    private func run(robot: RobotLink, url: String) async {
        refixing = false
        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(66))   // ~15 Hz is plenty for the map
            guard let capture, let frame = capture.session.currentFrame else { continue }
            let ar = arPose(frame.camera.transform)
            // Faster than anyone walks: ARKit's world moved, not the phone. Stay put and look again.
            if let last = lastAR, let shown = pose, frame.timestamp > last.time {
                let limit = 0.3 + 4 * Float(min(frame.timestamp - last.time, 1))
                if simd_distance(last.pose.xy, ar.xy) > limit {
                    slips += 1
                    tie.slipped(now: ar, shown: MapTie.Pose(xy: SIMD2(shown.x, shown.y), z: shown.z, yaw: shown.yaw, pitch: shown.pitch))
                }
            }
            lastAR = (ar, frame.timestamp)
            if let p = tie.place(ar) {
                let xy = p.xy
                if let last = lastXY, simd_distance(last, xy) < 0.5 { walked += simd_distance(last, xy) }
                lastXY = xy
                pose = MapPose(x: xy.x, y: xy.y, z: p.z, yaw: p.yaw, pitch: p.pitch)
            }
            lastFixAge = Date().timeIntervalSince(lastFix)
            // Quiet re-fix against drift: every ~5 s, or right away while the position rests on one photo or is in doubt.
            if !refixing, lastFixAge > (tie.needsFix ? 1 : 5), case .normal = frame.camera.trackingState,
               heading(frame.camera.transform) != nil {
                refixing = true
                let transform = frame.camera.transform
                // In doubt, ask for an answer that doesn't lean on the previous one.
                let fresh = tie.needsFix, note = followNote(), slip = slips
                Task { [weak self] in
                    let snap = await capture.localizationSnapshot(of: frame)
                    var fix: RobotLink.Pose?
                    if let snap { fix = await robot.localizePhone(url, snapshot: snap, quiet: true, fresh: fresh, note: note) }
                    guard let self else { return }
                    self.refixing = false
                    guard self.isFollowing, self.slips == slip else { return }
                    self.lastFix = Date()
                    if let fix, fix.ok, fix.inliers >= 40 { self.take(fix, at: transform) } else { self.lastOutcome = "none" }
                }
            }
        }
    }

    private func take(_ fix: RobotLink.Pose, at T: simd_float4x4) {
        let ar = arPose(T), rad = Float.pi / 180
        let map = MapTie.Pose(xy: SIMD2(Float(fix.x), Float(fix.y)), z: Float(fix.z), yaw: Float(fix.yaw_deg) * rad,
                              pitch: fix.pitch_deg.map { Float($0) * rad } ?? ar.pitch)
        lastOutcome = tie.add(MapTie.Fix(ar: ar, map: map, inliers: fix.inliers, time: Date().timeIntervalSinceReferenceDate)).rawValue
        lastFix = Date()
        if pose == nil, let p = tie.place(ar) {
            pose = MapPose(x: p.xy.x, y: p.xy.y, z: p.z, yaw: p.yaw, pitch: p.pitch)
        }
    }

    /// Where the phone thinks it is and what it made of the last fix; the robot link keeps it next to the new fix.
    private func followNote() -> String {
        guard let p = pose else { return "" }
        return String(format: "%.2f,%.2f,%.2f,%.1f,%d,%@", p.x, p.y, p.z, p.yaw * 180 / .pi, tie.support, lastOutcome)
    }

    /// ARKit's camera pose in "map-like" axes: (x, -z) across the floor, y up.
    private func arPose(_ T: simd_float4x4) -> MapTie.Pose {
        if let h = heading(T) { lastYaw = h }
        return MapTie.Pose(xy: SIMD2(T.columns.3.x, -T.columns.3.z), z: T.columns.3.y, yaw: lastYaw,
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
}
