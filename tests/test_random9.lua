--
-- power, noncentral distributions, random_integers, tomaxint.
--

local numlua = require("numlua")

test("random.power stays in [0, 1]", function()
  numlua.random.seed(91)
  local values = numlua.random.power(2, { 30 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= 0 and values[index] <= 1)
  end
  assert_error(function() numlua.random.power(0) end, "positive")
end)

test("noncentral_chisquare returns non-negative floats", function()
  numlua.random.seed(92)
  local values = numlua.random.noncentral_chisquare(3, 2, { 20 })
  assert_eq(values:dtype(), "float64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 0) end
  assert_error(function() numlua.random.noncentral_chisquare(0, 1) end,
    "positive")
end)

test("noncentral_f returns non-negative floats", function()
  numlua.random.seed(93)
  local values = numlua.random.noncentral_f(4, 7, 2, { 20 }):totable()
  for index = 1, #values do assert_true(values[index] >= 0) end
  assert_error(function() numlua.random.noncentral_f(4, 7, -1) end,
    "non-negative")
end)

test("random_integers is inclusive", function()
  numlua.random.seed(94)
  local values = numlua.random.random_integers(1, 3, { 40 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= 1 and values[index] <= 3)
  end
  local defaults = numlua.random.random_integers(2, nil, { 10 }):totable()
  for index = 1, #defaults do
    assert_true(defaults[index] >= 0 and defaults[index] <= 2)
  end
  assert_error(function() numlua.random.random_integers(3, 1) end,
    "low <= high")
end)

test("tomaxint returns bounded int64 values", function()
  numlua.random.seed(95)
  local values = numlua.random.tomaxint({ 10 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do
    assert_true(value >= 0 and value <= 2147483647)
  end
end)
