--
-- gamma, standard_gamma, beta, chisquare, standard_exponential.
--

local numlua = require("numlua")

test("random.gamma honors shape/scale and shape dimensions", function()
  numlua.random.seed(41)
  local values = numlua.random.gamma(2, 3, { 2, 2 })
  assert_shape(values, { 2, 2 })
  assert_eq(values:dtype(), "float64")
  for _, value in ipairs(values:reshape(-1):totable()) do
    assert_true(value >= 0)
  end
  assert_error(function() numlua.random.gamma(0) end, "positive")
  assert_error(function() numlua.random.gamma(1, 0) end, "positive")
end)

test("random.standard_gamma matches unit-scale gamma", function()
  numlua.random.seed(42)
  local standard = numlua.random.standard_gamma(2.5, { 5 }):totable()
  numlua.random.seed(42)
  local scaled = numlua.random.gamma(2.5, 1, { 5 }):totable()
  for index = 1, #standard do assert_eq(standard[index], scaled[index]) end
end)

test("random.beta stays in (0, 1)", function()
  numlua.random.seed(43)
  local values = numlua.random.beta(2, 5, { 40 }):totable()
  for index = 1, #values do
    assert_true(values[index] > 0 and values[index] < 1)
  end
  assert_error(function() numlua.random.beta(0, 1) end, "positive")
end)

test("random.chisquare returns non-negative values", function()
  numlua.random.seed(44)
  local values = numlua.random.chisquare(3, { 30 }):totable()
  for index = 1, #values do assert_true(values[index] >= 0) end
  assert_error(function() numlua.random.chisquare(0) end, "positive")
end)

test("standard_exponential is unit-scale exponential", function()
  numlua.random.seed(45)
  local standard = numlua.random.standard_exponential({ 5 }):totable()
  numlua.random.seed(45)
  local scaled = numlua.random.exponential(1, { 5 }):totable()
  for index = 1, #standard do assert_eq(standard[index], scaled[index]) end
end)
