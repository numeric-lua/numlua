--
-- numlua.random helpers.
--

local numlua = require("numlua")

test("random.seed makes rand deterministic", function()
  numlua.random.seed(123)
  local first = numlua.random.rand(2, 3)
  numlua.random.seed(123)
  local second = numlua.random.rand(2, 3)
  assert_true(first:equal(second))
  assert_shape(first, { 2, 3 })
  assert_eq(first:dtype(), "float64")
end)

test("rand values stay in [0, 1)", function()
  numlua.random.seed(7)
  local values = numlua.random.rand(100):totable()
  for index = 1, #values do
    assert_true(values[index] >= 0 and values[index] < 1)
  end
end)

test("randn returns finite float64 values", function()
  numlua.random.seed(9)
  local value = numlua.random.randn(1):item()
  assert_true(value == value and value ~= math.huge and value ~= -math.huge)
end)

test("uniform and randint honor ranges and dtypes", function()
  numlua.random.seed(11)
  local values = numlua.random.uniform(-2, 2, { 20 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= -2 and values[index] <= 2)
  end
  local integers = numlua.random.randint(1, 5, { 20 })
  assert_eq(integers:dtype(), "int64")
  for _, value in ipairs(integers:totable()) do
    assert_true(value >= 1 and value <= 4 and value % 1 == 0)
  end
end)

test("random helpers validate arguments", function()
  assert_error(function() numlua.random.seed(1.5) end, "integer")
  assert_error(function() numlua.random.randint(5, 1) end, "less than")
  assert_error(function() numlua.random.uniform(2, 1) end, "exceed")
  assert_error(function() numlua.random.rand(-1) end, "non-negative")
end)
