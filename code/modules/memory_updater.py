from torch import nn
import torch


class MemoryUpdater(nn.Module):
  def update_memory(self, unique_node_ids, unique_messages, timestamps):
    pass


class SequenceMemoryUpdater(MemoryUpdater):
  def __init__(self, memory, message_dimension, memory_dimension, device, monotonic=False):
    super(SequenceMemoryUpdater, self).__init__()
    self.memory = memory
    self.layer_norm = torch.nn.LayerNorm(memory_dimension)
    self.message_dimension = message_dimension
    self.device = device
    # When True the last-update clock is clamped so that it never moves backwards.
    # With end-of-batch updates a node that appears as both source and target inside
    # one batch can otherwise end up with a clock earlier than its true last event,
    # which makes the gap features (and any gap gate) see negative time differences.
    self.monotonic = monotonic

  def _clock(self, current_clock, unique_node_ids, timestamps):
    if not self.monotonic:
      return timestamps
    prev = current_clock[unique_node_ids]
    ts = timestamps.to(prev.device, prev.dtype) if torch.is_tensor(timestamps) \
        else torch.as_tensor(timestamps, device=prev.device, dtype=prev.dtype)
    return torch.maximum(prev, ts)

  def update_memory(self, unique_node_ids, unique_messages, timestamps):
    if len(unique_node_ids) <= 0:
      return

    memory = self.memory.get_memory(unique_node_ids)
    self.memory.last_update[unique_node_ids] = self._clock(
        self.memory.last_update, unique_node_ids, timestamps)

    updated_memory = self.memory_updater(unique_messages, memory)

    self.memory.set_memory(unique_node_ids, updated_memory)

  def get_updated_memory(self, unique_node_ids, unique_messages, timestamps):
    if len(unique_node_ids) <= 0:
      return self.memory.memory.data.clone(), self.memory.last_update.data.clone()

    updated_memory = self.memory.memory.data.clone()
    updated_memory[unique_node_ids] = self.memory_updater(unique_messages, updated_memory[unique_node_ids])

    updated_last_update = self.memory.last_update.data.clone()
    updated_last_update[unique_node_ids] = self._clock(
        updated_last_update, unique_node_ids, timestamps)

    return updated_memory, updated_last_update


class GRUMemoryUpdater(SequenceMemoryUpdater):
  def __init__(self, memory, message_dimension, memory_dimension, device, monotonic=False):
    super(GRUMemoryUpdater, self).__init__(memory, message_dimension, memory_dimension,
                                           device, monotonic=monotonic)

    self.memory_updater = nn.GRUCell(input_size=message_dimension,
                                     hidden_size=memory_dimension)


class RNNMemoryUpdater(SequenceMemoryUpdater):
  def __init__(self, memory, message_dimension, memory_dimension, device, monotonic=False):
    super(RNNMemoryUpdater, self).__init__(memory, message_dimension, memory_dimension,
                                           device, monotonic=monotonic)

    self.memory_updater = nn.RNNCell(input_size=message_dimension,
                                     hidden_size=memory_dimension)


def get_memory_updater(module_type, memory, message_dimension, memory_dimension, device,
                       ema_gate=False, mean_time_shift=0.0, std_time_shift=1.0,
                       monotonic=False):
  if module_type == "gru":
    return GRUMemoryUpdater(memory, message_dimension, memory_dimension, device,
                            monotonic=monotonic)
  elif module_type == "dual":
    return DualMemoryUpdater(memory, message_dimension, memory_dimension, device,
                             ema_gate=ema_gate, mean_time_shift=mean_time_shift,
                             std_time_shift=std_time_shift, monotonic=monotonic)
  elif module_type == "rnn":
    return RNNMemoryUpdater(memory, message_dimension, memory_dimension, device,
                            monotonic=monotonic)




class DualMemoryUpdater(SequenceMemoryUpdater):
  """Short-term GRU update + full-history running-mean long-term prototype."""
  def __init__(self, memory, message_dimension, memory_dimension, device,
               ema_gate=False, mean_time_shift=0.0, std_time_shift=1.0, monotonic=False):
    super(DualMemoryUpdater, self).__init__(memory, message_dimension, memory_dimension,
                                            device, monotonic=monotonic)
    self.memory_updater = nn.GRUCell(input_size=message_dimension,
                                     hidden_size=memory_dimension)

  def update_memory(self, unique_node_ids, unique_messages, timestamps):
    if len(unique_node_ids) <= 0:
      return
    s_old = self.memory.get_memory(unique_node_ids)
    l_old = self.memory.get_long_memory(unique_node_ids)
    cnt = self.memory.get_long_count(unique_node_ids).float()
    s_new = self.memory_updater(unique_messages, s_old)
    l_new = l_old + (s_new - l_old) / (cnt + 1.0).unsqueeze(-1)
    self.memory.last_update[unique_node_ids] = self._clock(
        self.memory.last_update, unique_node_ids, timestamps)
    self.memory.set_memory(unique_node_ids, s_new)
    self.memory.set_long_memory(unique_node_ids, l_new)
    self.memory.set_long_count(unique_node_ids, (cnt + 1.0).long())
