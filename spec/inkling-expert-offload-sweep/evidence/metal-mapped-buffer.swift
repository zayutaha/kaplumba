import Foundation
import Metal
import Darwin
let d = MTLCreateSystemDefaultDevice()!
let q = d.makeCommandQueue()!
let page = 16384
let size = 64 << 20
let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
let fd = open(url.path, O_RDWR | O_CREAT | O_EXCL, 0o600)
precondition(fd >= 0 && ftruncate(fd, off_t(size)) == 0)
defer { close(fd); try? FileManager.default.removeItem(at: url) }
let ptr = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)!
precondition(ptr != MAP_FAILED)
defer { munmap(ptr, size) }
let file = d.makeBuffer(bytesNoCopy: ptr, length: size, options: .storageModeShared, deallocator: nil)!
let src = d.makeBuffer(length: page, options: .storageModeShared)!
let dst = d.makeBuffer(length: page, options: .storageModeShared)!
memset(src.contents(), 7, page)
memset(ptr, 7, size)
precondition(msync(ptr, size, MS_SYNC) == 0)
func copy(_ source: MTLBuffer) {
    let c = q.makeCommandBuffer()!
    let b = c.makeBlitCommandEncoder()!
    b.copy(from: source, sourceOffset: 0, to: dst, destinationOffset: 0, size: page)
    b.endEncoding()
    c.commit()
    c.waitUntilCompleted()
    precondition(c.status == .completed && dst.contents().load(as: UInt8.self) == 7)
}
func footprint() {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/footprint")
    p.arguments = ["-f", "bytes", "--noCategories", String(getpid())]
    try! p.run()
    p.waitUntilExit()
}
copy(src)
footprint()
copy(file)
footprint()
