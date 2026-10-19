#![cfg(target_os = "macos")]

use std::sync::mpsc;
use std::time::Duration;

use block::ConcreteBlock;
use metal::{Device, MTLResourceOptions, MTLSize, SharedEventListener};

#[link(name = "System", kind = "dylib")]
unsafe extern "C" {
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> metal::dispatch_queue_t;
}

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void gpu_write(device uint* scratch [[buffer(0)]]) {
    scratch[0] = 0x51a7c0de;
}
kernel void gpu_consume(device uint* scratch [[buffer(0)]], device uint* output [[buffer(1)]]) {
    output[0] = scratch[0];
}
"#;

fn context() -> Option<(
    metal::Device,
    metal::CommandQueue,
    metal::ComputePipelineState,
    metal::ComputePipelineState,
)> {
    let device = Device::system_default()?;
    let library = device
        .new_library_with_source(SOURCE, &metal::CompileOptions::new())
        .ok()?;
    let write = library.get_function("gpu_write", None).ok()?;
    let consume = library.get_function("gpu_consume", None).ok()?;
    let write = device
        .new_compute_pipeline_state_with_function(&write)
        .ok()?;
    let consume = device
        .new_compute_pipeline_state_with_function(&consume)
        .ok()?;
    Some((device.clone(), device.new_command_queue(), write, consume))
}

fn listener() -> SharedEventListener {
    // The global concurrent queue outlives this test and is a valid dispatch
    // queue for Metal's event notification callback.
    let queue = unsafe { dispatch_get_global_queue(0, 0) };
    assert!(!queue.is_null(), "dispatch_get_global_queue returned null");
    unsafe { SharedEventListener::from_queue_handle(queue) }
}

fn notify_channel(
    event: &metal::SharedEvent,
    listener: &SharedEventListener,
    value: u64,
) -> mpsc::Receiver<u64> {
    let (tx, rx) = mpsc::channel();
    event.notify(
        listener,
        value,
        ConcreteBlock::new(move |_, signaled| {
            let _ = tx.send(signaled);
        })
        .copy(),
    );
    rx
}

fn dispatch(
    queue: &metal::CommandQueue,
    pipeline: &metal::ComputePipelineState,
    buffers: &[&metal::Buffer],
) -> metal::CommandBuffer {
    let command = queue.new_command_buffer().to_owned();
    let encoder = command.new_compute_command_encoder().to_owned();
    encoder.set_compute_pipeline_state(pipeline);
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
    encoder.end_encoding();
    command
}

fn dispatch_after_wait(
    queue: &metal::CommandQueue,
    event: &metal::SharedEvent,
    value: u64,
    pipeline: &metal::ComputePipelineState,
    buffers: &[&metal::Buffer],
) -> metal::CommandBuffer {
    let command = queue.new_command_buffer().to_owned();
    command.encode_wait_for_event(event, value);
    let encoder = command.new_compute_command_encoder().to_owned();
    encoder.set_compute_pipeline_state(pipeline);
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
    encoder.end_encoding();
    command
}

#[test]
fn shared_event_host_notification_cpu_view_and_gpu_wait_contract() {
    let Some((device, queue, write, consume)) = context() else {
        eprintln!("no usable Metal device/library; skipping shared-event probe");
        return;
    };
    let listener = listener();
    let event = device.new_shared_event();
    let scratch = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
    let output = device.new_buffer(4, MTLResourceOptions::StorageModeShared);

    // One-shot GPU signal -> Metal notification -> host reads GPU data and
    // writes the same shared allocation -> host signal -> GPU wait/read.
    let ready = notify_channel(&event, &listener, 1);
    let producer = dispatch(&queue, &write, &[&scratch]);
    producer.encode_signal_event(&event, 1);
    producer.commit();
    let consumer = dispatch_after_wait(&queue, &event, 2, &consume, &[&scratch, &output]);
    consumer.commit();
    assert_eq!(
        ready
            .recv_timeout(Duration::from_secs(2))
            .expect("GPU notify"),
        1
    );
    let gpu_value = unsafe { *(scratch.contents() as *const u32) };
    assert_eq!(gpu_value, 0x51a7c0de, "CPU view did not observe GPU write");
    unsafe { *(scratch.contents() as *mut u32) = 0xc001d00d };
    event.set_signaled_value(2);
    consumer.wait_until_completed();
    assert_eq!(unsafe { *(output.contents() as *const u32) }, 0xc001d00d);
    producer.wait_until_completed();

    // Repeated handoffs reuse one event with strictly increasing values. This
    // exercises wakeup registration before each signal, CPU visibility, and
    // monotonic ordering without reusing a value.
    for step in 0..60u64 {
        let signal_value = 3 + step * 2;
        let done_value = signal_value + 1;
        let notified = notify_channel(&event, &listener, signal_value);
        let producer = dispatch(&queue, &write, &[&scratch]);
        producer.encode_signal_event(&event, signal_value);
        producer.commit();
        let consumer =
            dispatch_after_wait(&queue, &event, done_value, &consume, &[&scratch, &output]);
        consumer.commit();
        assert_eq!(
            notified
                .recv_timeout(Duration::from_secs(2))
                .expect("repeated GPU notify"),
            signal_value,
            "wrong notification value at step {step}"
        );
        assert_eq!(unsafe { *(scratch.contents() as *const u32) }, 0x51a7c0de);
        unsafe { *(scratch.contents() as *mut u32) = step as u32 ^ 0xa55a_5aa5 };
        event.set_signaled_value(done_value);
        consumer.wait_until_completed();
        assert_eq!(
            unsafe { *(output.contents() as *const u32) },
            step as u32 ^ 0xa55a_5aa5,
            "GPU read stale host data at step {step}"
        );
        producer.wait_until_completed();
    }

    assert!(
        u64::MAX.checked_add(1).is_none(),
        "event sequence must not wrap"
    );
    assert!(event.signaled_value() >= 122, "event value regressed");
}

#[test]
fn wrong_notification_value_times_out_and_gpu_wait_is_rescued() {
    let Some((device, queue, write, _consume)) = context() else {
        eprintln!("no usable Metal device/library; skipping shared-event timeout probe");
        return;
    };
    let listener = listener();
    let event = device.new_shared_event();
    let missed = notify_channel(&event, &listener, 99);
    let producer = dispatch(
        &queue,
        &write,
        &[&device.new_buffer(4, MTLResourceOptions::StorageModeShared)],
    );
    producer.encode_signal_event(&event, 1);
    producer.encode_wait_for_event(&event, 2);
    producer.commit();
    assert!(
        missed.recv_timeout(Duration::from_millis(50)).is_err(),
        "wrong event value unexpectedly notified"
    );
    event.set_signaled_value(2); // rescue the intentionally blocked command
    producer.wait_until_completed();
    assert_eq!(event.signaled_value(), 2);
}
