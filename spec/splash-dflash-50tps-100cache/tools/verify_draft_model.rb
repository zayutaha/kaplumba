#!/usr/bin/env ruby
# frozen_string_literal: true

require 'json'
require 'fileutils'

DRAFT_DIR = "/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511/draft"
CONFIG_PATH = File.join(DRAFT_DIR, "config.json")
WEIGHTS_PATH = File.join(DRAFT_DIR, "model.safetensors")

class DraftModelVerifier
  def self.verify_config(config_data)
    arch = config_data["architectures"]
    raise "Invalid architecture: #{arch}" unless arch == ["DFlash2DraftModel"]

    hidden_size = config_data["hidden_size"]
    raise "Invalid hidden_size: #{hidden_size}" unless hidden_size == 2560

    num_layers = config_data["num_hidden_layers"]
    raise "Invalid num_hidden_layers: #{num_layers}" unless num_layers == 5

    dflash_cfg = config_data["dflash_config"]
    raise "Missing dflash_config" unless dflash_cfg.is_a?(Hash)

    target_layers = dflash_cfg["target_layer_ids"]
    raise "Invalid target_layer_ids: #{target_layers}" unless target_layers == [5, 15, 25, 35, 45]

    true
  end

  def self.verify_weights
    raise "Weights file missing: #{WEIGHTS_PATH}" unless File.exist?(WEIGHTS_PATH)
    size = File.size(WEIGHTS_PATH)
    # On-disk safetensors is 1,206,140,008 bytes (1.12 GiB) in BF16, quantized to 523 MB in RAM
    raise "Weights size unexpected: #{size} bytes" unless size == 1206140008
    size
  end
end

if __FILE__ == $PROGRAM_NAME
  puts "=== Verifying DFlash2 Draft Model Checkpoint ==="
  raw_config = File.read(CONFIG_PATH)
  config = JSON.parse(raw_config)

  DraftModelVerifier.verify_config(config)
  puts "  Config validation: PASS (Architecture: DFlash2DraftModel, 5 layers, target_layers=[5,15,25,35,45])"

  bytes = DraftModelVerifier.verify_weights
  puts sprintf("  Weights validation: PASS (model.safetensors: %d bytes / %.2f MiB)", bytes, bytes.to_f / 1024 / 1024)

  # Fail-first Sabotage Test (AGENTS.md §3.4)
  puts "\nRunning Fail-First Sabotage Test..."
  sabotaged_config = config.dup
  sabotaged_config["hidden_size"] = 1024 # invalid hidden size for Qwen3.8
  begin
    DraftModelVerifier.verify_config(sabotaged_config)
    puts "SABOTAGE FAILED: Did not catch invalid hidden size!"
    exit 1
  rescue StandardError => e
    puts "SABOTAGE PASSED: Correctly caught invalid config: #{e.message}"
  end

  puts "\nT1 Checkpoint verification complete: PASS."
end
