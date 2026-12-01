--
-- standard_normal, random_sample, exponential, poisson, geometric.
--

local numlua = require("numlua")

test("standard_normal/random_sample return shaped floats", function()
  numlua.random.seed(31)
  assert_shape(numlua.random.standard_normal({ 2, 2 }), { 2, 2 })
  local values = numlua.random.random_sample({ 50 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= 0 and values[index] < 1)
  end
end)

test("exponential returns non-negative values", function()
  numlua.random.seed(32)
  local values = numlua.random.exponential(2, { 30 }):totable()
  for index = 1, #values do assert_true(values[index] >= 0) end
  assert_eq(numlua.random.exponential():dtype(), "float64")
  assert_error(function() numlua.random.exponential(0) end, "positive")
end)

test("poisson handles zero and positive rates", function()
  numlua.random.seed(33)
  assert_eq(numlua.random.poisson(0, { 4 }):sum():item(), 0)
  local values = numlua.random.poisson(5, { 30 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 0) end
  assert_error(function() numlua.random.poisson(-1) end, "non-negative")
end)

test("geometric returns positive trial counts", function()
  numlua.random.seed(34)
  assert_tensor(numlua.random.geometric(1, { 4 }), { 1, 1, 1, 1 })
  local values = numlua.random.geometric(0.25, { 30 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 1) end
  assert_error(function() numlua.random.geometric(0) end, "(0, 1]")
end)

test("random distribution shapes are validated", function()
  assert_error(function() numlua.random.standard_normal(-1) end,
    "non-negative")
  assert_error(function() numlua.random.random_sample({ 2, -1 }) end,
    "non-negative")
end)
