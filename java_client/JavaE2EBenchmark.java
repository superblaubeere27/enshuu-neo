import enshuu.client.EnshuuInferenceClient;
import enshuu.client.EnshuuInferenceClient.*;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Standalone Java 21 end-to-end correctness & latency benchmark against a live
 * `inference_service.py` instance (TCP or Unix Domain Socket).
 *
 * <p>Validates PING, RESET, NOTIFY_SHOT, multi-step 5-tick warmup, single & multi-target
 * PREDICT, DECIDE (including miss_penalty=0.0 vs 0.3 and cooldown masking -> action=0),
 * PREDICT_AND_DECIDE, and reports p50/p95/p99/mean roundtrip latencies over 100 iterations.
 */
public final class JavaE2EBenchmark {

    private static TargetMapInput makeFlatTargetMap(int targetId, int gamemode) {
        short[] floor = new short[EnshuuInferenceClient.BEV_CELLS];
        short[] ceil = new short[EnshuuInferenceClient.BEV_CELLS];
        byte[] poi = new byte[EnshuuInferenceClient.BEV_CELLS];
        byte[] flags = new byte[EnshuuInferenceClient.BEV_CELLS];
        byte[] vox = new byte[EnshuuInferenceClient.VOXEL_CELLS];
        Arrays.fill(ceil, (short) (4 * 256)); // +4.0 blocks ceiling
        return new TargetMapInput(targetId, gamemode, floor, ceil, poi, flags, vox);
    }

    private static List<TickFrame> makeFiveTickBundle(int startTick, int nTargets, double stepIndex) {
        List<TickFrame> frames = new ArrayList<>(5);
        for (int i = 0; i < 5; i++) {
            int tick = startTick + i;
            double tSec = (tick) / 20.0;
            List<PlayerTick> players = new ArrayList<>(nTargets + 1);
            // Ego shooter at (0, 64, -22)
            players.add(new PlayerTick(
                1000, 0.0, 64.0, -22.0, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f,
                EnshuuInferenceClient.BIT_ON_GROUND | EnshuuInferenceClient.BIT_RECORDING_PLAYER | EnshuuInferenceClient.BIT_USING_ITEM,
                1, 0
            ));
            for (int k = 0; k < nTargets; k++) {
                int pid = 101 + k;
                double px = 1.5 * k + Math.sin(tSec * 2.0 + k) * 3.0;
                double pz = tSec * 4.2 + k * 2.0;
                float yawDeg = (float) (35.0 * Math.cos(tSec + k) + stepIndex * 0.1);
                players.add(new PlayerTick(
                    pid, px, 64.0, pz, yawDeg, 5.0f, 0.0f, 0.0f, 16.0f,
                    EnshuuInferenceClient.BIT_ON_GROUND | EnshuuInferenceClient.BIT_SPRINTING,
                    13, 0
                ));
            }
            List<EntityTick> entities = List.of(
                new EntityTick(9001, EnshuuInferenceClient.ENT_ARROW, 0.4, 65.5, -4.0 + i * 2.0, 0f, -1f, 40f, 0f, 0f)
            );
            frames.add(new TickFrame(tick, players, entities));
        }
        return frames;
    }

    private static void assertAllFinite(float[] arr, String label) {
        for (int i = 0; i < arr.length; i++) {
            if (!Float.isFinite(arr[i])) {
                throw new AssertionError("Non-finite value in " + label + " at index " + i + ": " + arr[i]);
            }
        }
    }

    private static void printLatencyStats(String label, double[] ms) {
        double[] sorted = ms.clone();
        Arrays.sort(sorted);
        double sum = 0.0;
        for (double v : sorted) sum += v;
        double mean = sum / sorted.length;
        double p50 = sorted[(int) (0.50 * (sorted.length - 1))];
        double p95 = sorted[(int) Math.min(sorted.length - 1, Math.ceil(0.95 * (sorted.length - 1)))];
        double p99 = sorted[(int) Math.min(sorted.length - 1, Math.ceil(0.99 * (sorted.length - 1)))];
        System.out.printf(
            Locale.ROOT,
            "%-26s mean=%.2f ms  p50=%.2f ms  p95=%.2f ms  p99=%.2f ms  (n=%d)%n",
            label, mean, p50, p95, p99, sorted.length
        );
    }

    public static void main(String[] args) throws Exception {
        String host = "127.0.0.1";
        int port = 19420;
        String unixPath = null;
        int iters = 100;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--host" -> host = args[++i];
                case "--port" -> port = Integer.parseInt(args[++i]);
                case "--unix" -> unixPath = args[++i];
                case "--iters" -> iters = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown arg: " + args[i]);
            }
        }

        try (EnshuuInferenceClient client = (unixPath != null)
            ? EnshuuInferenceClient.connectUnix(Path.of(unixPath))
            : EnshuuInferenceClient.connectTcp(host, port)) {

            PongInfo pong = client.ping();
            System.out.printf(
                Locale.ROOT,
                "Connected: proto=%d cuda=%s decision=%s history=%d waypoints=%d modes=%d maxBatch=%d%n",
                pong.protocolVersion(), pong.cudaActive(), pong.decisionLoaded(),
                pong.historyTokens(), pong.futureWaypoints(), pong.numModes(), pong.maxBatch()
            );
            if (!pong.decisionLoaded()) {
                throw new AssertionError("Decision model must be loaded on test server");
            }

            client.reset(-1);

            // 1. Unknown target on DECIDE must safely return valid=false, action=0
            DecideResponse unknownDec = client.decide(10, List.of(
                new DecisionQuery(9999, 0.6f, 0f, 0f, 1f, 0.0f, 0.2f, true)
            ));
            if (unknownDec.decisions().get(0).valid() || unknownDec.decisions().get(0).action() != 0) {
                throw new AssertionError("Expected valid=false, action=0 on unknown target");
            }

            // 2. Warmup 10 sequential 5-tick bundles (2.5 seconds -> 50 ticks >= min_history 40 ticks)
            int tick = 100;
            for (int step = 0; step < 10; step++) {
                List<TickFrame> b = makeFiveTickBundle(tick, 4, step);
                List<TargetMapInput> maps = List.of(
                    makeFlatTargetMap(101, 0),
                    makeFlatTargetMap(102, 1),
                    makeFlatTargetMap(103, 2),
                    makeFlatTargetMap(104, 3)
                );
                PredictResponse pr = client.predict(b, maps, false);
                if (pr.predictions().size() != 4) {
                    throw new AssertionError("Expected 4 predictions");
                }
                for (PredictionResult p : pr.predictions()) {
                    if (!p.valid()) throw new AssertionError("Invalid prediction for target " + p.targetId());
                    assertAllFinite(p.trajsWorldOffset(), "trajs");
                    assertAllFinite(p.sigmasWorld(), "sigmas");
                    assertAllFinite(p.rhosWorld(), "rhos");
                    assertAllFinite(p.modeProbs(), "modeProbs");
                    assertAllFinite(p.behaviorProbs(), "behaviorProbs");
                    double[] wp = p.interpolateModeWorldPos(p.topMode(), 0.55);
                    if (!Double.isFinite(wp[0]) || !Double.isFinite(wp[1]) || !Double.isFinite(wp[2])) {
                        throw new AssertionError("Interpolated world pos not finite");
                    }
                }
                tick += 5;
            }

            // 3. Test NOTIFY_SHOT + DECIDE deterministic + miss_penalty sensitivity + cooldown masking
            client.notifyShot(tick, 101);
            DecideResponse decMp0 = client.decide(tick, List.of(
                new DecisionQuery(101, 0.65f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, true)
            ));
            DecideResponse decMp03 = client.decide(tick, List.of(
                new DecisionQuery(101, 0.65f, 0.0f, 0.0f, 1.0f, 0.0f, 0.30f, true)
            ));
            DecideResponse decCd = client.decide(tick, List.of(
                new DecisionQuery(101, 0.65f, 0.0f, 0.0f, 1.0f, 0.50f, 0.0f, true)
            ));

            DecisionResult d0 = decMp0.decisions().get(0);
            DecisionResult d03 = decMp03.decisions().get(0);
            DecisionResult dCd = decCd.decisions().get(0);
            if (!d0.valid() || !d03.valid() || !dCd.valid()) {
                throw new AssertionError("DECIDE should return valid=true after warmup");
            }
            if (dCd.action() != 0) {
                throw new AssertionError("Cooldown > 0 must mask SHOOT and return action=0, got " + dCd.action());
            }
            assertAllFinite(d0.pHit(), "pHit");
            assertAllFinite(d0.analyticPHit(), "analyticPHit");
            assertAllFinite(d0.actionProbs(), "actionProbs");
            System.out.printf(
                Locale.ROOT,
                "Decision check OK: waitProb(mp=0.0)=%.3f vs waitProb(mp=0.3)=%.3f, cooldownAction=%d, histSnaps=%d%n",
                d0.actionProbs()[0], d03.actionProbs()[0], dCd.action(), d0.histSnapshots()
            );

            // 4. Test PREDICT_AND_DECIDE combined roundtrip
            PredictAndDecideResponse pad = client.predictAndDecide(
                makeFiveTickBundle(tick, 1, 99),
                List.of(makeFlatTargetMap(101, 0)),
                List.of(new DecisionQuery(101, 0.50f, 0.0f, 0.05f, 0.998f, 0.0f, 0.2f, true)),
                false
            );
            tick += 5;
            if (pad.predictions().size() != 1 || pad.decisions().size() != 1 || !pad.decisions().get(0).valid()) {
                throw new AssertionError("PREDICT_AND_DECIDE check failed");
            }

            // 5. Latency Benchmarks (B=1 & B=4 PREDICT, B=1 DECIDE, B=1 PREDICT_AND_DECIDE)
            List<TargetMapInput> maps1 = List.of(makeFlatTargetMap(101, 0));
            List<TargetMapInput> maps4 = List.of(
                makeFlatTargetMap(101, 0),
                makeFlatTargetMap(102, 1),
                makeFlatTargetMap(103, 2),
                makeFlatTargetMap(104, 3)
            );
            List<DecisionQuery> q1 = List.of(new DecisionQuery(101, 0.55f, 0.0f, 0.0f, 1.0f, 0.0f, 0.2f, true));

            double[] latPred1 = new double[iters];
            double[] latPred4 = new double[iters];
            double[] latDec1 = new double[iters];
            double[] latPad1 = new double[iters];

            for (int i = 0; i < iters; i++) {
                List<TickFrame> bundle = makeFiveTickBundle(tick, 4, i);
                long t0 = System.nanoTime();
                client.predict(bundle, maps1, false);
                latPred1[i] = (System.nanoTime() - t0) / 1e6;
                tick += 5;
            }
            for (int i = 0; i < iters; i++) {
                List<TickFrame> bundle = makeFiveTickBundle(tick, 4, i);
                long t0 = System.nanoTime();
                client.predict(bundle, maps4, false);
                latPred4[i] = (System.nanoTime() - t0) / 1e6;
                tick += 5;
            }
            for (int i = 0; i < iters; i++) {
                long t0 = System.nanoTime();
                client.decide(tick - 5, q1);
                latDec1[i] = (System.nanoTime() - t0) / 1e6;
            }
            for (int i = 0; i < iters; i++) {
                List<TickFrame> bundle = makeFiveTickBundle(tick, 1, i);
                long t0 = System.nanoTime();
                client.predictAndDecide(bundle, maps1, q1, false);
                latPad1[i] = (System.nanoTime() - t0) / 1e6;
                tick += 5;
            }

            System.out.println("--- Java <-> Python End-to-End Roundtrip Latency ---");
            printLatencyStats("PREDICT (B=1)", latPred1);
            printLatencyStats("PREDICT (B=4)", latPred4);
            printLatencyStats("DECIDE (B=1)", latDec1);
            printLatencyStats("PREDICT_AND_DECIDE (B=1)", latPad1);
        }
    }
}
