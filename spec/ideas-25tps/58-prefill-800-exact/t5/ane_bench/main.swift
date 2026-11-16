// T5 ANE microbenchmark (research tool, NOT product code; never loads the LLM).
// Loads a Core ML .mlpackage with computeUnits = .cpuAndNeuralEngine, prints the per-op compute plan
// (MLComputePlan: which device each op is scheduled on), times N predictions, and optionally writes the
// output as raw fp16 for exactness checks.
//   ane_bench <mlpackage> [--iters N] [--warm N] [--in x.f16] [--out y.f16] [--load-only --hold SEC]
import CoreML
import Foundation

func arg(_ name: String) -> String? {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: name), i + 1 < a.count else { return nil }
    return a[i + 1]
}
let flags = Set(CommandLine.arguments)
let modelPath = CommandLine.arguments[1]
let iters = Int(arg("--iters") ?? "30")!
let warm = Int(arg("--warm") ?? "5")!
let inPath = arg("--in")
let outPath = arg("--out")
let loadOnly = flags.contains("--load-only")
let hold = Double(arg("--hold") ?? "0")!

func fail(_ s: String) -> Never {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
    exit(1)
}

func placement(_ compiled: URL, _ cfg: MLModelConfiguration) async throws -> (ane: Int, cpu: Int, gpu: Int, other: Int, opKinds: [String: Int]) {
    let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: cfg)
    guard case let .program(prog) = plan.modelStructure, let mainFn = prog.functions["main"] else {
        fail("no program structure")
    }
    var ane = 0, cpu = 0, gpu = 0, other = 0
    var kinds: [String: Int] = [:]
    for op in mainFn.block.operations where op.operatorName != "const" {
        kinds[op.operatorName, default: 0] += 1
        let dev: MLComputeDevice? = plan.deviceUsage(for: op)?.preferred
        switch dev {
        case .neuralEngine?: ane += 1
        case .cpu?: cpu += 1
        case .gpu?: gpu += 1
        default: other += 1
        }
    }
    return (ane, cpu, gpu, other, kinds)
}

func run() async {
    let src = URL(fileURLWithPath: modelPath)
    let compiled: URL
    do { compiled = try await MLModel.compileModel(at: src) } catch { fail("compile failed: \(error)") }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let model: MLModel
    do { model = try MLModel(contentsOf: compiled, configuration: cfg) } catch { fail("load failed: \(error)") }

    let inName = model.modelDescription.inputDescriptionsByName.keys.sorted().first!
    let outName = model.modelDescription.outputDescriptionsByName.keys.sorted().first!
    let inShape = model.modelDescription.inputDescriptionsByName[inName]!.multiArrayConstraint!.shape.map { $0.intValue }
    let outShape = model.modelDescription.outputDescriptionsByName[outName]!.multiArrayConstraint!.shape.map { $0.intValue }
    // [M,K] -> [M,N] (linear) or NCHW [1,K,1,M] -> [1,N,1,M] (conv1x1); data files are in the model's own layout
    let nchw = inShape.count == 4
    let M = nchw ? inShape[3] : inShape[0], K = nchw ? inShape[1] : inShape[1], N = nchw ? outShape[1] : outShape[1]
    print("model \(src.lastPathComponent) in=\(inName)\(inShape) out=\(outName)\(outShape)")

    if let p = try? await placement(compiled, cfg) {
        print("placement: ANE=\(p.ane) CPU=\(p.cpu) GPU=\(p.gpu) other=\(p.other) ops=\(p.opKinds)")
    }
    if loadOnly {
        print("load-only: model resident, holding \(hold)s")
        fflush(stdout)
        try? await Task.sleep(nanoseconds: UInt64(hold * 1e9))
        return
    }

    let inArr = try! MLMultiArray(shape: inShape.map { NSNumber(value: $0) }, dataType: .float16)
    if let ip = inPath {
        let data = try! Data(contentsOf: URL(fileURLWithPath: ip))
        precondition(data.count == M * K * 2, "input size mismatch")
        let p = inArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: UInt16.self)
            for i in 0..<(M * K) { p[i] = src[i] }
        }
    } else {
        let p = inArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        for i in 0..<(M * K) { p[i] = 0x3C00 } // 1.0
    }
    let provider = try! MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: inArr)])

    var lastOut: MLMultiArray?
    var times: [Double] = []
    for i in 0..<(warm + iters) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let res: MLFeatureProvider
        do { res = try await model.prediction(from: provider) } catch { fail("prediction failed: \(error)") }
        let t1 = DispatchTime.now().uptimeNanoseconds
        if i >= warm { times.append(Double(t1 - t0) / 1e6) }
        lastOut = res.featureValue(for: outName)?.multiArrayValue
    }
    times.sort()
    let med = times[times.count / 2]
    let flop = 2.0 * Double(M) * Double(K) * Double(N)
    print(String(format: "timing: iters=%d median=%.3f ms min=%.3f max=%.3f  TFLOPS(median)=%.3f  TFLOPS(best)=%.3f",
                 iters, med, times.first!, times.last!, flop / (med * 1e-3) / 1e12, flop / (times.first! * 1e-3) / 1e12))

    if let op = outPath, let out = lastOut {
        // write the output in its logical row-major order (shape as the model declares it)
        let s = out.strides.map { $0.intValue }
        let shp = outShape
        let total = shp.reduce(1, *)
        let p = out.dataPointer.assumingMemoryBound(to: UInt16.self)
        var buf = [UInt16](repeating: 0, count: total)
        if shp.count == 2 {
            for r in 0..<shp[0] { for c in 0..<shp[1] { buf[r * shp[1] + c] = p[r * s[0] + c * s[1]] } }
        } else {  // rank 4: [1, N, 1, M]
            for c in 0..<shp[1] { for m in 0..<shp[3] { buf[c * shp[3] + m] = p[c * s[1] + m * s[3]] } }
        }
        let data = buf.withUnsafeBufferPointer { Data(buffer: $0) }
        try! data.write(to: URL(fileURLWithPath: op))
        print("wrote output fp16 shape \(shp) to \(op) (strides \(s))")
    }
}

let sem = DispatchSemaphore(value: 0)
Task { await run(); sem.signal() }
sem.wait()
