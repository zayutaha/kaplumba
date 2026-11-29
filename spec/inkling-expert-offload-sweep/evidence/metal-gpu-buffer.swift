import Foundation
import Metal
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let buffer = device.makeBuffer(length: 256 << 20, options: .storageModeShared)!
func measure(_ label: String) {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/footprint")
    p.arguments = ["-f", "bytes", "--noCategories", String(getpid())]
    let pipe = Pipe()
    p.standardOutput = pipe
    try! p.run()
    let output = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    let line = String(decoding: output, as: UTF8.self).split(separator: "\n").first { $0.contains("Footprint:") }!
    print(label, line)
}
func fill(_ bytes: Int, target: MTLBuffer) {
    let command = queue.makeCommandBuffer()!
    let blit = command.makeBlitCommandEncoder()!
    blit.fill(buffer: target, range: 0..<bytes, value: 7)
    blit.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    precondition(command.status == .completed)
}
let control = device.makeBuffer(length: 16384, options: .storageModeShared)!
fill(16384, target: control)
measure("untouched")
fill(16384, target: buffer)
measure("one GPU page")
fill(buffer.length / 2, target: buffer)
measure("half GPU")
