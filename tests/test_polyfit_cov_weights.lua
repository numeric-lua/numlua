--
-- polyfit weights/rcond/full/cov and weighted covariance.
--

local numlua = require("numlua")

test("polyfit supports observation weights", function()
  local coefficients = numlua.polyfit({ 0, 1, 2 }, { 1, 3, 100 }, 1,
    nil, nil, { 1, 1, 0 })
  assert_tensor(coefficients, { 2, 1 }, 1e-6)
  assert_error(function()
    numlua.polyfit({ 0, 1 }, { 1, 2 }, 1, nil, nil, { 0, 0 })
  end, "positive sum")
end)

test("polyfit exposes rcond rank behavior", function()
  local coefficients, residuals, rank, singular = numlua.polyfit(
    { 0, 1, 2 }, { 1, 3, 5 }, 1, 1e20, true)
  assert_eq(rank:item(), 0)
  assert_eq(residuals:numel(), 0)
  assert_eq(singular:numel(), 2)
  assert_tensor(coefficients, { 0, 0 }, 1e-6)
end)

test("polyfit full returns residuals, rank, and singular values", function()
  local coefficients, residuals, rank, singular = numlua.polyfit(
    { 0, 1, 2, 3 }, { 0, 1, 4, 9 }, 2, nil, true)
  assert_tensor(coefficients, { 1, 0, 0 }, 1e-6)
  assert_near(residuals:item(), 0, 1e-12)
  assert_eq(rank:item(), 3)
  assert_eq(singular:numel(), 3)
end)

test("polyfit cov returns coefficient covariance", function()
  local coefficients, covariance = numlua.polyfit(
    { 0, 1, 2, 3 }, { 1, 3, 5, 7 }, 1, nil, false, nil, true)
  assert_tensor(coefficients, { 2, 1 }, 1e-6)
  assert_shape(covariance, { 2, 2 })
  assert_near(covariance:get(1, 1), 0, 1e-10)
  assert_error(function()
    numlua.polyfit({ 0, 1 }, { 1, 3 }, 1, nil, false, nil, true)
  end, "covariance")
end)

test("cov accepts frequency and analytic weights", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "float64" })
  assert_near(numlua.cov(values, nil, true, 0, { 1, 1, 2 }):item(),
    0.6875, 1e-10)
  assert_near(numlua.cov(values, nil, true, 0, nil, { 1, 1, 2 }):item(),
    0.6875, 1e-10)
  assert_error(function()
    numlua.cov(values, nil, true, 1, { 1, 1.5, 2 })
  end, "integers")
end)
