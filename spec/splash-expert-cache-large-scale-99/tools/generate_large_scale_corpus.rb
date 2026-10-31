#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'fileutils'
require 'digest'
require 'time'

# Deterministic Pseudo-Random Generator for Reproducibility
class SeededRNG
  def initialize(seed = 1337)
    @state = seed
  end

  def next_u32
    @state = (@state * 1664525 + 1013904223) & 0xFFFFFFFF
  end

  def rand_int(min, max)
    min + (next_u32 % (max - min + 1))
  end

  def choice(array)
    array[rand_int(0, array.size - 1)]
  end
end

OUTPUT_DIR = File.expand_path('../corpus', __dir__)
FileUtils.mkdir_p(OUTPUT_DIR)

DOMAINS = %w[coding chat explanation unexpected]
LENGTHS = [128, 512, 1024, 2048, 4096]
CONTEXT_BANDS = %w[short medium extended long_64k]

CODING_TOPICS = [
  "Implement a zero-copy lockless ring buffer in C++20 with atomic head/tail pointers and memory orders.",
  "Write an AST parser and type checker for a subset of Rust including traits, lifetimes, and pattern matching.",
  "Construct an optimized Apple Metal compute kernel for 2:4 sparse matrix-matrix multiplication in fp16.",
  "Design a high-throughput B+ tree index engine with write-ahead logging and concurrent latch crabbing in Go.",
  "Implement an asynchronous actor runtime with work-stealing dequeues and cooperative scheduling in Zig.",
  "Write an instruction decoder and disassembler for 64-bit ARMv8.5-A NEON vector instructions in C99."
]

CHAT_TOPICS = [
  "Analyze the trade-offs between Paxos, Raft, and Viewstamped Replication for distributed state machines.",
  "Explain how speculative execution vulnerabilities like Spectre and Meltdown exploit hardware branch predictors.",
  "Discuss the comparative economics and latency profiles of optical circuit switching versus packet electrical switching in AI supercomputers.",
  "Critique the design of garbage collection algorithms in V8 versus the Java ZGC collector under multi-terabyte heaps.",
  "Debate the theoretical bounds of Shannon channel capacity in millimeter-wave wireless mesh topologies."
]

EXPLANATION_TOPICS = [
  "Provide a rigorous mathematical derivation of the FlashAttention backward pass with online softmax scaling.",
  "Explain the internal microarchitectural differences between Apple M4 Pro Performance cores and Efficiency cores.",
  "Derive the convergence guarantees for stochastic gradient descent under non-convex Polyak-Lojasiewicz conditions.",
  "Detail how the macOS Mach virtual memory subsystem coordinates `phys_footprint`, compressor pools, and dirty page lists."
]

UNEXPECTED_TEMPLATES = [
  "Parse, analyze, and repair the following high-entropy compiler diagnostic dump and AST syntax tree:\n```json\n{\"ast_node\": \"BinaryExpr\", \"operator\": \"Shr\", \"lhs\": {\"kind\": \"Ident\", \"val\": \"0x7ffee4b2\", \"entropy\": 0.941}, \"rhs\": {\"kind\": \"Cast\", \"target\": \"u64\", \"val\": [102, 255, 12, 0, 89, 44, 23]}, \"flags\": [\"UNALIGNED_READ\", \"REG_SPILL\", \"SIMD_CROSS_LANE\"]}\n```\nExplain every register state transition and memory barrier.",
  "Inspect this Linux dmesg and eBPF trace buffer dump containing kernel page faults and interrupt storm logs:\n[  412.894102] trap divide error rip:7f4a12 b8 rsp:7fff91 err:0\n[  412.894105] nvme 0000:01:00.0: async completion timeout queue 14 cid 9820\n[  412.894108] kworker/u128:2 invoked oom-killer: gfp_mask=0x140cca, order=0\nPerform root cause diagnosis with register dissection.",
  "Analyze this raw HTTP/2 framing log containing hex stream multiplexing and HPACK decompression headers:\nHEADERS: stream=13, flags=END_HEADERS, weight=16, path=/api/v2/expert/route/snapshot\nDATA: stream=13, flags=0x0, len=16384, payload=a9f230...8b11\nRST_STREAM: stream=9, code=INTERNAL_ERROR\nVerify stream concurrency invariants and state machine transitions."
]

def generate_context_text(rng, target_tokens, topic)
  # Generate coherent repetitive/varying technical prose to reach desired token length
  paragraphs = []
  paragraphs << "System Instruction: You are an expert systems engineer and computer scientist. Context specification and background:\n"
  
  sample_lexicon = [
    "virtual address translation", "translation lookaside buffer", "simdgroup matrix multiplication",
    "direct memory access controller", "unified memory coherence protocol", "cache line invalidation",
    "speculative decode verification", "mixture of experts router entropy", "prefix tree tokenization",
    "quantized weight staging buffer", "asynchronous page eviction", "recurrent state space model"
  ]

  approx_words_needed = (target_tokens * 0.75).to_i
  current_words = 0

  while current_words < approx_words_needed
    phrase = rng.choice(sample_lexicon)
    sentence = "The execution pipeline monitors #{phrase} under high-bandwidth throughput workloads, ensuring that invariant properties are preserved without memory leaks or race conditions. "
    paragraphs << sentence
    current_words += sentence.split.size
  end

  paragraphs << "\nPrompt Task:\n#{topic}\n"
  paragraphs.join
end

rng = SeededRNG.new(20261031)

total_prompts = (ARGV[0] || 50).to_i
puts "Generating #{total_prompts} deterministic multi-domain sessions..."

manifest = {
  version: 1,
  total_sessions: total_prompts,
  created_at: Time.now.utc.iso8601,
  sessions: []
}

total_prompts.times do |idx|
  domain = DOMAINS[idx % DOMAINS.size]
  length = LENGTHS[idx % LENGTHS.size]
  context_band = CONTEXT_BANDS[idx % CONTEXT_BANDS.size]
  
  target_context_tokens = case context_band
                          when 'short' then rng.rand_int(256, 1024)
                          when 'medium' then rng.rand_int(2048, 4096)
                          when 'extended' then rng.rand_int(8192, 16384)
                          when 'long_64k' then rng.rand_int(32768, 64000)
                          end

  topic = case domain
          when 'coding' then rng.choice(CODING_TOPICS)
          when 'chat' then rng.choice(CHAT_TOPICS)
          when 'explanation' then rng.choice(EXPLANATION_TOPICS)
          when 'unexpected' then rng.choice(UNEXPECTED_TEMPLATES)
          end

  # Multi-turn setup: 1 to 4 turns
  turns_count = (length >= 1024 && domain == 'chat') ? rng.rand_int(2, 4) : 1
  tokens_per_turn = length / turns_count

  full_prompt = generate_context_text(rng, target_context_tokens, topic)
  prompt_sha = Digest::SHA256.hexdigest(full_prompt)

  session = {
    id: sprintf("session-%04d-%s-%s-%dtok", idx + 1, domain, context_band, length),
    index: idx + 1,
    domain: domain,
    context_band: context_band,
    approx_prompt_tokens: target_context_tokens,
    prompt_chars: full_prompt.size,
    prompt_sha256: prompt_sha,
    generation_tokens: length,
    turns_count: turns_count,
    tokens_per_turn: tokens_per_turn,
    topic: topic[0..120]
  }

  session_file = File.join(OUTPUT_DIR, "#{session[:id]}.txt")
  File.write(session_file, full_prompt)
  manifest[:sessions] << session
end

manifest_path = File.join(OUTPUT_DIR, 'manifest.json')
File.write(manifest_path, JSON.pretty_generate(manifest))

summary = {
  total_sessions: manifest[:sessions].size,
  domain_counts: manifest[:sessions].group_by { |s| s[:domain] }.transform_values(&:size),
  generation_depths: manifest[:sessions].group_by { |s| s[:generation_tokens] }.transform_values(&:size),
  context_bands: manifest[:sessions].group_by { |s| s[:context_band] }.transform_values(&:size),
  manifest_sha256: Digest::SHA256.hexdigest(JSON.pretty_generate(manifest))
}

summary_path = File.expand_path('../evidence/manifest_summary.json', __dir__)
File.write(summary_path, JSON.pretty_generate(summary))

puts "Successfully generated #{manifest[:sessions].size} sessions in #{OUTPUT_DIR}."
puts "Manifest summary saved to #{summary_path}."
puts JSON.pretty_generate(summary)
