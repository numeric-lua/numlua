--
-- numlua.lib.stride_tricks module.
--

local numlua = require("numlua")

test("stride_tricks.as_strided builds a strided view", function()
  local st = numlua.lib.stride_tricks
  assert_tensor(st.as_strided({ 1, 2, 3, 4 }, { 2, 2 }, { 2, 1 }),
    { { 1, 2 }, { 3, 4 } })
  assert_error(function()
    st.as_strided({ 1, 2 }, { 2, 2 }, { 1 })
  end, "same length")
end)

test("stride_tricks.sliding_window_view alias", function()
  local st = numlua.lib.stride_tricks
  assert_tensor(st.sliding_window_view({ 1, 2, 3, 4 }, 2),
    { { 1, 2 }, { 2, 3 }, { 3, 4 } })
end)

test("stride_tricks.broadcast_to alias", function()
  local st = numlua.lib.stride_tricks
  assert_tensor(st.broadcast_to({ 1, 2 }, { 2, 2 }),
    { { 1, 2 }, { 1, 2 } })
end)

test("stride_tricks.broadcast_arrays alias", function()
  local st = numlua.lib.stride_tricks
  local left, right = st.broadcast_arrays({ 1, 2 }, { { 3 }, { 4 } })
  assert_tensor(left, { { 1, 2 }, { 1, 2 } })
  assert_tensor(right, { { 3, 3 }, { 4, 4 } })
end)

test("stride_tricks.broadcast_shapes alias", function()
  local st = numlua.lib.stride_tricks
  local shape = st.broadcast_shapes({ 3, 1 }, { 1, 2 })
  assert_eq(shape[1], 3)
  assert_eq(shape[2], 2)
end)
