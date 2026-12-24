--
-- numlua.lib.Arrayterator and numlua.flatiter.
--

local numlua = require("numlua")

test("Arrayterator constructor exposes properties and tensor", function()
  local t = numlua.reshape(numlua.arange(24), { 2, 3, 4 })
  local it = numlua.lib.Arrayterator(t, 5)
  assert_eq(it.ndim, 3)
  assert_eq(it.size, 24)
  assert_near(it.shape, { 2, 3, 4 })
  assert_tensor(it:tensor(), { { { 0, 1, 2, 3 }, { 4, 5, 6, 7 },
    { 8, 9, 10, 11 } }, { { 12, 13, 14, 15 }, { 16, 17, 18, 19 },
    { 20, 21, 22, 23 } } })
  assert_error(function()
    numlua.lib.Arrayterator(t, 0)
  end, "positive integer")
end)

test("Arrayterator slice creates sub-iterators", function()
  local t = numlua.reshape(numlua.arange(12), { 3, 4 })
  local it = numlua.lib.Arrayterator(t):slice(1, 2, 3):slice(2, 2, 4, 2)
  assert_near(it.shape, { 2, 2 })
  assert_eq(it.size, 4)
  assert_tensor(it:tensor(), { { 5, 7 }, { 9, 11 } })
  assert_tensor(numlua.lib.Arrayterator(t):slice(2, -2, -1):tensor(),
    { { 2, 3 }, { 6, 7 }, { 10, 11 } })
  assert_error(function()
    numlua.lib.Arrayterator(t):slice(3, 1, 1)
  end, "out of range")
end)

test("Arrayterator blocks yields chunks respecting buf_size", function()
  local t = numlua.reshape(numlua.arange(24), { 2, 3, 4 })
  local it = numlua.lib.Arrayterator(t, 5)
  local chunks = {}
  for block in it:blocks() do chunks[#chunks + 1] = block end
  assert_eq(#chunks, 6)
  local total = 0
  for _, block in ipairs(chunks) do
    total = total + block:numel()
    assert_true(block:numel() <= 5)
  end
  assert_eq(total, 24)
  assert_near(chunks[1]:sizes(), { 1, 1, 4 })
  local sliced = numlua.lib.Arrayterator(t, 2):slice(1, 1, 1):slice(2, 1, 1)
  local first = sliced:blocks()()
  assert_near(first:sizes(), { 1, 1, 2 })
end)

test("Arrayterator flat iterates scalar values", function()
  local t = numlua.reshape(numlua.arange(6), { 2, 3 })
  local it = numlua.lib.Arrayterator(t):slice(1, 2, 2)
  local values = {}
  for value in it:flat() do values[#values + 1] = value end
  assert_near(values, { 3, 4, 5 })
end)

test("flatiter returns a flat element iterator", function()
  local t = numlua.reshape(numlua.arange(6), { 2, 3 })
  local next_value = numlua.flatiter(t)
  local values = {}
  local value = next_value()
  while value ~= nil do
    values[#values + 1] = value
    value = next_value()
  end
  assert_near(values, { 0, 1, 2, 3, 4, 5 })
  assert_eq(numlua.flatiter({})(), nil)
end)
