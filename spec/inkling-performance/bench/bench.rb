#!/usr/bin/env ruby
# Direct llama.cpp benchmark client. Only --live performs HTTP requests.
require 'json'
require 'net/http'
require 'optparse'
require 'digest'
require 'uri'

module InklingBench
  SEEDS = [1234, 31415, 27182].freeze
  PREFILL_LENGTHS = [1024, 2048, 8192, 16384].freeze
  DECODE_KINDS = %w[prose code followup_8k].freeze
  module_function

  def parse_json(body, label)
    value = JSON.parse(body)
    raise "#{label}: expected JSON object" unless value.is_a?(Hash)
    raise "#{label}: server error: #{value['error']}" if value.key?('error')
    value
  rescue JSON::ParserError => e
    raise "#{label}: malformed JSON: #{e.message}"
  end

  def token_count(response)
    tokens = response.fetch('tokens') { raise '/tokenize response missing tokens' }
    raise '/tokenize tokens must be an array' unless tokens.is_a?(Array)
    tokens.length
  end

  def completion_result(response)
    timings = response.fetch('timings') { raise '/completion response missing timings' }
    raise '/completion timings must be an object' unless timings.is_a?(Hash)
    %w[prompt_n prompt_ms prompt_per_second predicted_n predicted_ms predicted_per_second].each do |key|
      raise "/completion timings missing #{key}" unless timings.key?(key)
    end
    raise '/completion response missing content' unless response.key?('content') || response.key?('tokens')
    response
  end

  def check_prompt_count(expected, timings)
    actual = timings.fetch('prompt_n') { raise '/completion timings missing prompt_n' }.to_i
    raise "completion prompt count mismatch: expected #{expected}, got #{actual}" unless actual == expected
    actual
  end

  def request(base, path, body)
    uri = URI.join(base.end_with?('/') ? base : base + '/', path.sub(%r{^/}, ''))
    req = Net::HTTP::Post.new(uri)
    req['Content-Type'] = 'application/json'
    req.body = JSON.generate(body)
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    res = Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == 'https', open_timeout: 10, read_timeout: 1800) { |http| http.request(req) }
    elapsed = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - start) * 1000
    raise "#{path}: HTTP #{res.code}: #{res.body}" unless res.is_a?(Net::HTTPSuccess)
    [parse_json(res.body, path), elapsed]
  end

  def identity(path)
    raise "missing model file: #{path}" unless File.file?(path)
    { path: File.expand_path(path), size: File.size(path), sha256: Digest::SHA256.file(path).hexdigest }
  end

  def render(base, messages)
    response, = request(base, '/apply-template', { messages: messages })
    prompt = response.fetch('prompt') { raise '/apply-template response missing prompt' }
    raise '/apply-template prompt must be a string' unless prompt.is_a?(String)
    [prompt, tokenize(base, prompt)]
  end

  def tokenize(base, prompt)
    response, = request(base, '/tokenize', { content: prompt, add_special: false, parse_special: true })
    token_count(response)
  end

  def prefill_prompt(base, desired)
    # Grow then binary-search a single user message; every candidate is measured
    # only after the server applies its actual chat template.
    content = 'x'
    count = nil
    loop do
      _, count = render(base, [{ role: 'user', content: content }])
      break if count >= desired
      content += ' x' * [desired - count, 64].max
    end
    lo = 1
    hi = content.length
    best = nil
    while lo <= hi
      mid = (lo + hi) / 2
      candidate = content[0, mid]
      prompt, got = render(base, [{ role: 'user', content: candidate }])
      if got == desired
        best = prompt
        break
      elsif got < desired
        lo = mid + 1
      else
        hi = mid - 1
      end
    end
    raise "cannot construct exact #{desired}-token templated prompt (nearest count #{count})" unless best
    best
  end

  def exact_followup(base, desired)
    messages = decode_messages('followup_8k')
    index = messages.length - 1
    source = messages[index][:content]
    filler = ' x'
    lo = 0
    hi = 1
    count = nil
    loop do
      messages[index][:content] = source + filler * hi
      _, count = render(base, messages)
      break if count >= desired
      hi *= 2
    end
    hi *= filler.length
    best = nil
    while lo <= hi
      mid = (lo + hi) / 2
      messages[index][:content] = source + (filler * hi)[0, mid]
      candidate, got = render(base, messages)
      if got == desired
        best = candidate
        break
      elsif got < desired
        lo = mid + 1
      else
        hi = mid - 1
      end
    end
    raise "cannot construct exact #{desired}-token follow-up (initial upper count #{count})" unless best
    best
  end

  def decode_messages(kind)
    case kind
    when 'prose' then [{ role: 'user', content: 'Explain why the seasons change, with a clear everyday example.' }]
    when 'code' then [{ role: 'user', content: 'Write a Ruby method that returns the first duplicate in an array, with a short example.' }]
    when 'followup_8k'
      messages = []
      24.times do |i|
        messages << { role: 'user', content: "Earlier question #{i}: summarize item #{i} from this discussion." }
        messages << { role: 'assistant', content: "Earlier answer #{i}: item #{i} is a distinct point in our ongoing discussion." }
      end
      messages << { role: 'user', content: 'Using the earlier discussion, compare the first and last items and explain the difference.' }
      messages
    else raise "unknown decode category: #{kind}"
    end
  end

  def completion(base, prompt, payload)
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    response, request_ms = request(base, '/completion', payload.merge(prompt: prompt, cache_prompt: false, stream: false))
    response = completion_result(response)
    { response: response, client_ms: request_ms, wall_ms: (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started) * 1000 }
  end

  def record(base, target, drafter, kind, prompt, exact_count, payload, repeat)
    measured = completion(base, prompt, payload)
    result = measured[:response]
    timings = result.fetch('timings')
    server_tokens = check_prompt_count(exact_count, timings)
    { case: kind, repeat: repeat, request: payload, prompt_tokens: exact_count,
      server_prompt_tokens: timings['prompt_n'], generated_tokens: timings['predicted_n'],
      timings: timings.slice('prompt_ms', 'prompt_per_second', 'predicted_ms', 'predicted_per_second'),
      client_wall_ms: measured[:wall_ms], sampled_output: result['content'], output_token_ids: result['tokens'],
      target: target, drafter: drafter }.compact
  end

  def matrix(base, target, drafter, output)
    File.open(output, 'w') do |file|
      file.sync = true
      DECODE_KINDS.each do |kind|
        prompt, count = kind == 'followup_8k' ? [exact_followup(base, 8192), 8192] : render(base, decode_messages(kind))
        SEEDS.each do |seed|
          payload = { n_predict: 256, temperature: 0.7, top_p: 0.95, top_k: 20, seed: seed }
          file.puts JSON.generate(record(base, target, drafter, "decode_#{kind}", prompt, count, payload, seed))
        end
      end
      PREFILL_LENGTHS.each do |length|
        prompt = prefill_prompt(base, length)
        actual = tokenize(base, prompt)
        raise "prefill count mismatch: expected #{length}, got #{actual}" unless actual == length
        3.times do |repeat|
          payload = { n_predict: 0 }
          file.puts JSON.generate(record(base, target, drafter, "prefill_#{length}", prompt, length, payload, repeat + 1))
        end
      end
    end
  end

  def self_check
    fixtures = JSON.parse(File.read(File.join(__dir__, 'fixtures.json')))
    raise 'fixture categories incomplete' unless fixtures.fetch('decode_categories').sort == DECODE_KINDS.sort
    raise 'fixture lengths incomplete' unless fixtures.fetch('prefill_lengths') == PREFILL_LENGTHS
    fixture_response = fixtures.fetch('completion')
    completion_result(fixture_response)
    raise 'prompt count fixture failed' unless check_prompt_count(2, fixture_response['timings']) == 2
    begin
      check_prompt_count(3, fixture_response['timings'])
      raise 'accepted server prompt count mismatch'
    rescue RuntimeError => e
      raise unless e.message.include?('prompt count mismatch')
    end
    begin
      completion_result('content' => 'bad')
      raise 'accepted malformed completion fixture'
    rescue RuntimeError => e
      raise unless e.message.include?('missing timings')
    end
    begin
      raise 'count mismatch accepted' unless fixtures.fetch('count_mismatch')['actual'] != fixtures.fetch('count_mismatch')['expected']
      raise "prefill count mismatch: expected #{fixtures['count_mismatch']['expected']}, got #{fixtures['count_mismatch']['actual']}"
    rescue RuntimeError => e
      raise unless e.message.include?('count mismatch')
    end
    begin
      parse_json('{bad', '/fixture')
      raise 'accepted malformed JSON fixture'
    rescue RuntimeError => e
      raise unless e.message.include?('malformed JSON')
    end
    puts 'fixtures: ok (decode categories, four prefill lengths, mismatch, malformed JSON/response)'
  end
end

options = { mode: 'dry-run', output: 'inkling-results.jsonl' }
OptionParser.new do |o|
  o.banner = 'ruby bench.rb [--dry-run|--fixtures|--live URL] [--target PATH --drafter PATH] [--output FILE]'
  o.on('--dry-run') { options[:mode] = 'dry-run' }
  o.on('--fixtures') { options[:mode] = 'fixtures' }
  o.on('--live URL') { |v| options[:mode] = 'live'; options[:url] = v }
  o.on('--target PATH') { |v| options[:target] = v }
  o.on('--drafter PATH') { |v| options[:drafter] = v }
  o.on('--output FILE') { |v| options[:output] = v }
end.parse!

case options[:mode]
when 'fixtures' then InklingBench.self_check
when 'dry-run'
  cases = []
  InklingBench::DECODE_KINDS.each { |kind| InklingBench::SEEDS.each { |seed| cases << ["decode_#{kind}", seed] } }
  InklingBench::PREFILL_LENGTHS.each { |n| 3.times { |i| cases << ["prefill_#{n}", i + 1] } }
  abort "expected 21 cases, got #{cases.length}" unless cases.length == 21
  cases.each { |kind, repeat| puts "#{kind} repeat=#{repeat}" }
  puts 'dry-run: 21 cases; no network or model access'
when 'live'
  abort 'live mode requires --target and --drafter for identity checks' unless options[:target] && options[:drafter]
  target = InklingBench.identity(options[:target])
  drafter = InklingBench.identity(options[:drafter])
  InklingBench.matrix(options[:url], target, drafter, options[:output])
else abort 'unknown mode'
end
