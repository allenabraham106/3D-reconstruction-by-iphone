// swiftc ios/PhoneScan/MapTie.swift tests/map_tie_tests.swift -parse-as-library -o /tmp/map_tie && /tmp/map_tie
//
// Replays a walk through a real basement: (seconds, x, y, z, yaw°, pitch°, matches) from localizing the phone's
// camera, one photo at a time. ARKit is played by the same walk in a turned and shifted frame.
import Foundation
import simd

let walk: [(Double, Float, Float, Float, Float, Float, Int)] = [
    (4.6, 1.04, -0.91, 1.50, -163, -17, 141), (5.8, 0.56, -0.88, 1.54, -153, -17, 211), (7.4, 0.08, -0.97, 1.51, -110, -23, 249),
    (14.2, -0.53, -1.38, 1.47, -130, -33, 229), (16.2, 0.43, -1.01, 1.44, 63, -29, 53), (19.0, 1.41, -1.35, 1.51, -85, -26, 195),
    (20.6, 1.31, -1.96, 1.51, -132, -26, 66), (31.4, 0.91, 0.18, 1.55, -18, -19, 179), (32.2, 0.88, 0.49, 1.54, -27, -20, 243),
    (33.8, 0.46, 0.62, 1.53, -44, -16, 51), (36.2, 0.05, 1.39, 1.55, -155, -17, 41), (39.0, 0.08, 1.96, 1.48, 89, -23, 157),
    (39.8, 0.05, 2.21, 1.53, 75, -24, 112), (45.8, -0.37, 2.14, 1.52, -61, -20, 106), (51.4, -0.49, 2.09, 1.50, -120, -23, 45)]

let rad = Float.pi / 180

@main
struct MapTieTests {
    static var failures = 0

    static func check(_ ok: Bool, _ what: String) {
        print(ok ? "ok    \(what)" : "FAIL  \(what)")
        if !ok { failures += 1 }
    }

    /// The largest distance between where the tie puts the phone and where it was, over the walk after `from`.
    /// `slipAt`: ARKit's world jumps then. `fix` can replace a fix or drop it.
    static func run(slipAt: Double = .infinity, told: Bool = false, from: Double = 0,
                    fix change: (Double, MapTie.Pose) -> MapTie.Pose? = { $1 }) -> (worst: Float, end: Float) {
        var tie = MapTie(), worst: Float = 0, end: Float = 0, slipped = false
        var shown: MapTie.Pose?
        for (t, x, y, z, yaw, pitch, n) in walk {
            let truth = MapTie.Pose(xy: SIMD2(x, y), z: z, yaw: yaw * rad, pitch: pitch * rad)
            let turn: Float = t >= slipAt ? 1.9 : 0.7, shift: SIMD2<Float> = t >= slipAt ? SIMD2(-1.5, 2.5) : SIMD2(3, -1)
            let ar = MapTie.Pose(xy: MapTie.rotate(truth.xy - shift, -turn), z: z - 1.4, yaw: MapTie.wrap(truth.yaw - turn), pitch: truth.pitch)
            if t >= slipAt, !slipped {
                slipped = true
                if told, let shown { tie.slipped(now: ar, shown: shown) }
            }
            if let map = change(t, truth) { _ = tie.add(MapTie.Fix(ar: ar, map: map, inliers: n, time: t)) }
            shown = tie.place(ar)
            if let shown, t >= from {
                end = simd_distance(shown.xy, truth.xy)
                worst = max(worst, end)
            }
        }
        return (worst, end)
    }

    static func main() {
        check(run().worst < 0.05, "a clean walk is followed")
        // the bug from the basement test: one photo matched 1.3 m off moved the phone, and every right answer after
        // that was thrown out for being too far away
        for t in walk.dropFirst(2).map(\.0) {
            let r = run { at, p in
                var q = p
                if at == t { q.xy += SIMD2(-1.0, -0.85) }
                return q
            }
            check(r.worst < 0.05, "one wrong fix at \(t) s is ignored")
        }
        check(run { at, p in
            var q = p
            if at == 14.2 { q.xy += SIMD2(-1.0, -0.85) } else if at == 16.2 { q.xy += SIMD2(0.9, 1.2) }
            return q
        }.worst < 0.05, "two wrong fixes in a row that disagree are ignored")
        // a first fix in the wrong place mustn't stick
        let wrongStart = run(from: 7) { at, p in
            var q = p
            if at == 4.6 { q.xy += SIMD2(2, 1) }
            return q
        }
        check(wrongStart.worst < 0.05, "a wrong first fix is put right by the next two")
        check(run(slipAt: 30, from: 32).worst < 0.05, "ARKit slips unnoticed: right again after two fixes")
        check(run(slipAt: 30, told: true, from: 32).worst < 0.05, "ARKit slips and is caught: right again")
        // gravity: a match with the camera tilted wrong is never used, even as the only one
        var tie = MapTie()
        let ar = MapTie.Pose(xy: .zero, z: 0, yaw: 0, pitch: -0.4)
        check(tie.add(.init(ar: ar, map: .init(xy: .one, z: 1.5, yaw: 0, pitch: -0.8), inliers: 300, time: 0)) == .rejected
              && tie.place(ar) == nil, "a fix with the wrong tilt is thrown out")
        if failures > 0 { exit(1) }
    }
}
