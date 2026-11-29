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
copy(src)
copy(file)

let anon = d.makeBuffer(length: size, options: .storageModeShared)!
memset(anon.contents(), 7, size)
let block = 128 << 10
for i in 0..<(size / block) {
    let tag = UInt8(truncatingIfNeeded: i * 71 + (i >> 8))
    ptr.storeBytes(of: tag, toByteOffset: i * block, as: UInt8.self)
    anon.contents().storeBytes(of: tag, toByteOffset: i * block, as: UInt8.self)
}
precondition(msync(ptr, size, MS_SYNC) == 0)
let output = d.makeBuffer(length: size, options: .storageModeShared)!
func sweep(_ source: MTLBuffer) -> Double {
    let c = q.makeCommandBuffer()!
    let b = c.makeBlitCommandEncoder()!
    for i in 0..<(size / block) {
        let offset = ((i * 197) % (size / block)) * block
        b.copy(from: source, sourceOffset: offset, to: output, destinationOffset: i * block, size: block)
    }
    b.endEncoding()
    c.commit()
    c.waitUntilCompleted()
    precondition(c.status == .completed)
    for i in 0..<(size / block) {
        let sourceIndex = (i * 197) % (size / block)
        precondition(output.contents().load(fromByteOffset: i * block, as: UInt8.self)
                     == UInt8(truncatingIfNeeded: sourceIndex * 71 + (sourceIndex >> 8)))
    }
    return (c.gpuEndTime - c.gpuStartTime) * 1000
}
print("warm", sweep(anon), sweep(file))
var a: [Double] = [], m: [Double] = []
for round in 0..<24 {
    if round % 2 == 0 { a.append(sweep(anon)); m.append(sweep(file)) }
    else { m.append(sweep(file)); a.append(sweep(anon)) }
}
func median(_ x: [Double]) -> Double {
    let s = x.sorted()
    return (s[11] + s[12]) / 2
}
print("anonymous", a)
print("mapped", m)
print("median ms anonymous", median(a), "mapped", median(m))
withExtendedLifetime(file) {}
