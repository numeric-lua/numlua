--
-- logistic, laplace, rayleigh, dirichlet, multinomial.
--

local numlua = require("numlua")

test("logistic/laplace return finite float64 values", function()
  numlua.random.seed(51)
  local logistic = numlua.random.logistic(0, 1, { 20 }):totable()
  local laplace = numlua.random.laplace(0, 1, { 20 }):totable()
  for index = 1, #logistic do
    assert_true(logistic[index] == logistic[index])
    assert_true(laplace[index] == laplace[index])
  end
  assert_error(function() numlua.random.logistic(0, 0) end, "positive")
end)

test("rayleigh returns non-negative values", function()
  numlua.random.seed(52)
  local values = numlua.random.rayleigh(2, { 20 }):totable()
  for index = 1, #values do assert_true(values[index] >= 0) end
  assert_error(function() numlua.random.rayleigh(0) end, "positive")
end)

test("dirichlet rows sum to one", function()
  numlua.random.seed(53)
  local values = numlua.random.dirichlet({ 1, 2, 3 }, { 2 })
  assert_shape(values, { 2, 3 })
  for row = 1, 2 do
    local total = 0
    for column = 1, 3 do total = total + values:get(row, column) end
    assert_near(total, 1, 1e-12)
  end
  assert_error(function() numlua.random.dirichlet({ 0, 1 }) end, "positive")
end)

test("multinomial counts sum to trials", function()
  numlua.random.seed(54)
  local values = numlua.random.multinomial(10, { 0.2, 0.3, 0.5 }, { 2 })
  assert_shape(values, { 2, 3 })
  assert_eq(values:dtype(), "int64")
  for row = 1, 2 do
    assert_eq(values:get(row, 1) + values:get(row, 2) + values:get(row, 3), 10)
  end
  assert_error(function() numlua.random.multinomial(-1, { 1 }) end,
    "non-negative")
end)

test("dirichlet/multinomial validate probability vectors", function()
  assert_error(function() numlua.random.dirichlet({}) end, "1-D")
  assert_error(function() numlua.random.multinomial(2, { 0, 0 }) end,
    "positive sum")
  assert_error(function() numlua.random.multinomial(2, { -1, 2 }) end,
    "non-negative")
end)
