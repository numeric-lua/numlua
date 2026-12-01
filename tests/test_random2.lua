--
-- random normal/binomial/choice/shuffle/permutation.
--

local numlua = require("numlua")

test("random.normal respects loc/scale and shape", function()
  numlua.random.seed(21)
  local values = numlua.random.normal(10, 0.5, { 50 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= 8.5 and values[index] <= 11.5)
  end
  assert_shape(numlua.random.normal(0, 1, { 2, 3 }), { 2, 3 })
  assert_error(function() numlua.random.normal(0, -1) end, "non-negative")
end)

test("random.binomial returns bounded int64 counts", function()
  numlua.random.seed(22)
  local values = numlua.random.binomial(10, 0.3, { 20 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do
    assert_true(value >= 0 and value <= 10 and value % 1 == 0)
  end
  assert_error(function() numlua.random.binomial(2, 1.5) end, "[0, 1]")
end)

test("random.choice samples with replacement", function()
  numlua.random.seed(23)
  local values = numlua.random.choice(numlua.array({ 10, 20, 30 },
    { dtype = "int64" }), { 8 })
  assert_shape(values, { 8 })
  for _, value in ipairs(values:totable()) do
    assert_true(value == 10 or value == 20 or value == 30)
  end
  local weighted = numlua.random.choice({ 1, 2 }, { 10 }, true,
    numlua.array({ 1, 0 }, { dtype = "float64" }))
  assert_tensor(weighted, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
end)

test("random.choice without replacement is unique", function()
  numlua.random.seed(24)
  local values = numlua.random.choice({ 1, 2, 3, 4 }, 4, false):totable()
  table.sort(values)
  assert_eq(table.concat(values, ","), "1,2,3,4")
  assert_error(function() numlua.random.choice({ 1, 2 }, 3, false) end,
    "without replacement")
end)

test("random.shuffle mutates and permutation returns a copy", function()
  numlua.random.seed(25)
  local values = numlua.array({ 1, 2, 3, 4 }, { dtype = "int64" })
  assert_true(numlua.random.shuffle(values) == values)
  local sorted = values:totable()
  table.sort(sorted)
  assert_eq(table.concat(sorted, ","), "1,2,3,4")
  local source = numlua.array({ 5, 6, 7 }, { dtype = "int64" })
  local permuted = numlua.random.permutation(source)
  assert_tensor(source, { 5, 6, 7 })
  assert_eq(permuted:numel(), 3)
  assert_shape(numlua.random.permutation(0), { 0 })
end)
