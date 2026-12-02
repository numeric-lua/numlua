--
-- standard_t, f, negative_binomial, logseries, multivariate_normal.
--

local numlua = require("numlua")

test("standard_t and f return positive-shape floats", function()
  numlua.random.seed(71)
  local t = numlua.random.standard_t(5, { 20 })
  assert_eq(t:dtype(), "float64")
  for _, value in ipairs(t:totable()) do assert_true(value == value) end
  local f = numlua.random.f(4, 7, { 2, 2 })
  assert_shape(f, { 2, 2 })
  for _, value in ipairs(f:reshape(-1):totable()) do
    assert_true(value >= 0)
  end
  assert_error(function() numlua.random.standard_t(0) end, "positive")
  assert_error(function() numlua.random.f(1, 0) end, "positive")
end)

test("negative_binomial counts failures", function()
  numlua.random.seed(72)
  assert_tensor(numlua.random.negative_binomial(3, 1, { 4 }),
    { 0, 0, 0, 0 })
  local values = numlua.random.negative_binomial(2, 0.5, { 20 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 0) end
  assert_error(function() numlua.random.negative_binomial(-1, 0.5) end,
    "non-negative")
end)

test("logseries returns positive integer counts", function()
  numlua.random.seed(73)
  local values = numlua.random.logseries(0.5, { 20 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 1) end
  assert_error(function() numlua.random.logseries(1) end, "(0, 1)")
end)

test("multivariate_normal respects mean shape", function()
  numlua.random.seed(74)
  local values = numlua.random.multivariate_normal({ 1, 2 },
    { { 1, 0 }, { 0, 4 } }, { 10 })
  assert_shape(values, { 10, 2 })
  assert_eq(values:dtype(), "float64")
  local one = numlua.random.multivariate_normal({ 1, 2 },
    { { 1, 0 }, { 0, 4 } })
  assert_shape(one, { 2 })
  assert_error(function()
    numlua.random.multivariate_normal({ 1, 2 }, { { 1 } })
  end, "covariance")
end)

test("multivariate_normal validates mean", function()
  assert_error(function()
    numlua.random.multivariate_normal({}, { {} })
  end, "mean")
end)
