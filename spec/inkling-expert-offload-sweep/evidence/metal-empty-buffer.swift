import Foundation
import Metal
let gpu = MTLCreateSystemDefaultDevice()!
func footprint() {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/footprint")
    p.arguments = ["-f", "bytes", "--noCategories", String(getpid())]
    try! p.run()
    p.waitUntilExit()
}
footprint()
let b = gpu.makeBuffer(length: 256*1024*1024, options: .storageModeShared)!
print("allocated, untouched")
footprint()
memset(b.contents(), 7, b.length/2)
print("half written")
footprint()
withExtendedLifetime(b) {}
