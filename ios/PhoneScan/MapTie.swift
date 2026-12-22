import Foundation
import simd

/// Where ARKit's own world sits in the robot map, worked out from several localization fixes instead of the last one.
///
/// One photo can be matched to the wrong spot, and ARKit can slip (blank walls, a covered camera). So a fix only
/// moves the phone if it agrees with others: a lone odd one is ignored, and when the newest fixes agree with each
/// other but not with the tie, ARKit has slipped and they take over.
///
/// Both frames are level, so a tie is a turn about the vertical plus an offset. ARKit positions here are
/// "map-like": (x, -z) across the floor, y up. No UIKit or ARKit, so tests/map_tie_tests.swift runs it on any Mac.
struct MapTie {
    /// A camera pose, in either frame: metres and radians, yaw counter-clockwise, pitch + looking up.
    struct Pose {
        var xy: SIMD2<Float>, z: Float, yaw: Float, pitch: Float
    }

    struct Fix {
        var ar: Pose
        var map: Pose
        var inliers: Int
        var time: Double
    }

    enum Outcome: String { case first, agrees, waiting, switched, rejected }

    private(set) var theta: Float = 0
    private(set) var offset: SIMD2<Float> = .zero
    private(set) var dz: Float = 0
    /// Fixes behind the tie: 0 is no tie yet (or ARKit slipped), 1 is a single photo's word.
    private(set) var support = 0
    /// Something disagreed since: check again soon.
    private(set) var doubted = false
    private var fixes: [Fix] = []
    private var hasTie = false

    static let near: Float = 0.4, sameTurn: Float = 12 * .pi / 180, sameHeight: Float = 0.25

    var needsFix: Bool { support < 2 || doubted }

    func place(_ p: Pose) -> Pose? {
        guard hasTie else { return nil }
        return Pose(xy: Self.rotate(p.xy, theta) + offset, z: p.z + dz, yaw: p.yaw + theta, pitch: p.pitch)
    }

    mutating func add(_ fix: Fix) -> Outcome {
        // ARKit knows which way is down to a fraction of a degree: a fix that disagrees is a wrong match.
        guard abs(fix.map.pitch - fix.ar.pitch) < 8 * .pi / 180 else {
            if hasTie { doubted = true }
            return .rejected
        }
        fixes.removeAll { fix.time - $0.time > 90 }
        fixes.append(fix)
        if fixes.count > 12 { fixes.removeFirst() }
        guard hasTie else { settle(on: [fix]); return .first }

        let friends = fixes.filter { agree($0, fix) }
        if fits(fix) {
            settle(on: friends)
            return .agrees
        }
        // Not where the tie says. A second opinion decides, and it must be another view: the same photo
        // twice makes the same mistake twice.
        let others = friends.filter { $0.time < fix.time && !fits($0) }
        let anotherView = others.contains {
            simd_distance($0.ar.xy, fix.ar.xy) > 0.25 || abs(Self.wrap($0.ar.yaw - fix.ar.yaw)) > 15 * .pi / 180
        }
        if anotherView || others.count >= 2 {
            fixes = others + [fix]
            settle(on: fixes)
            return .switched
        }
        doubted = true
        return .waiting
    }

    /// ARKit's world jumped: keep `shown` where it is on the map until new fixes say otherwise.
    mutating func slipped(now: Pose, shown: Pose) {
        guard hasTie else { return }
        fixes = []
        support = 0
        doubted = true
        theta = Self.wrap(shown.yaw - now.yaw)
        offset = shown.xy - Self.rotate(now.xy, theta)
        dz = shown.z - now.z
    }

    // MARK: Inside

    /// Does the current tie put this fix's camera where the fix says?
    private func fits(_ f: Fix) -> Bool {
        guard let p = place(f.ar) else { return false }
        return simd_distance(p.xy, f.map.xy) < Self.near && abs(Self.wrap(p.yaw - f.map.yaw)) < Self.sameTurn
            && abs(p.z - f.map.z) < Self.sameHeight
    }

    /// Would one tie explain both fixes?
    private func agree(_ a: Fix, _ b: Fix) -> Bool {
        let turnA = a.map.yaw - a.ar.yaw, turnB = b.map.yaw - b.ar.yaw
        guard abs(Self.wrap(turnA - turnB)) < Self.sameTurn,
              abs((a.map.z - a.ar.z) - (b.map.z - b.ar.z)) < Self.sameHeight else { return false }
        let mid = turnA + Self.wrap(turnB - turnA) / 2
        return simd_distance(Self.rotate(b.ar.xy - a.ar.xy, mid), b.map.xy - a.map.xy) < Self.near
    }

    /// The tie that fits these fixes best; newer ones and ones with more matches count for more.
    private mutating func settle(on group: [Fix]) {
        guard let last = group.last else { return }
        let weights = group.map { Float(min($0.inliers, 200)) * Float(pow(0.5, (last.time - $0.time) / 20)) }
        let total = max(weights.reduce(0, +), 1e-6)
        let base = last.map.yaw - last.ar.yaw
        var turn: Float = 0, shift = SIMD2<Float>.zero, lift: Float = 0
        for (f, w) in zip(group, weights) { turn += w / total * Self.wrap(f.map.yaw - f.ar.yaw - base) }
        theta = Self.wrap(base + turn)
        for (f, w) in zip(group, weights) {
            shift += w / total * (f.map.xy - Self.rotate(f.ar.xy, theta))
            lift += w / total * (f.map.z - f.ar.z)
        }
        offset = shift
        dz = lift
        support = group.count
        doubted = false
        hasTie = true
    }

    static func rotate(_ v: SIMD2<Float>, _ a: Float) -> SIMD2<Float> {
        SIMD2(cos(a) * v.x - sin(a) * v.y, sin(a) * v.x + cos(a) * v.y)
    }

    static func wrap(_ a: Float) -> Float { remainder(a, 2 * .pi) }
}
