--
-- pareto, weibull, lognormal, gumbel, standard_cauchy.
--

local numlua = require("numlua")

test("random.pareto returns values at least one", function()
  numlua.random.seed(61)
  local values = numlua.random.pareto(2, { 30 }):totable()
  for index = 1, #values do assert_true(values[index] >= 1) end
  assert_error(function() numlua.random.pareto(0) end, "positive")
end)

test("random.weibull returns non-negative values", function()
  numlua.random.seed(62)
  local values = numlua.random.weibull(1.5, { 30 }):totable()
  for index = 1, #values do assert_true(values[index] >= 0) end
  assert_error(function() numlua.random.weibull(-1) end, "positive")
end)

test("random.lognormal returns positive values", function()
  numlua.random.seed(63)
  local values = numlua.random.lognormal(0, 0.5, { 30 }):totable()
  for index = 1, #values do assert_true(values[index] > 0) end
  assert_error(function() numlua.random.lognormal(0, -1) end, "non-negative")
end)

test("random.gumbel returns finite floats", function()
  numlua.random.seed(64)
  local values = numlua.random.gumbel(0, 1, { 20 }):totable()
  for index = 1, #values do assert_true(values[index] == values[index]) end
  assert_error(function() numlua.random.gumbel(0, 0) end, "positive")
end)

test("random.standard_cauchy returns shaped floats", function()
  numlua.random.seed(65)
  local values = numlua.random.standard_cauchy({ 2, 3 })
  assert_shape(values, { 2, 3 })
  assert_eq(values:dtype(), "float64")
  for _, value in ipairs(values:reshape(-1):totable()) do
    assert_true(value == value)
  end
end)
