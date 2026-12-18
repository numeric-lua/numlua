--
-- Additional NumPy quantile interpolations.
--

local numlua = require("numlua")

local values = { 1, 2, 3, 4 }

test("interpolated_inverted_cdf and hazen", function()
  assert_near(numlua.quantile(values, 0.25, nil, nil,
    "interpolated_inverted_cdf"), 1, 1e-9)
  assert_near(numlua.quantile(values, 0.25, nil, nil, "hazen"), 1.5, 1e-9)
end)

test("weibull interpolation", function()
  assert_near(numlua.quantile(values, 0.25, nil, nil, "weibull"),
    1.25, 1e-9)
end)

test("median_unbiased interpolation", function()
  assert_near(numlua.quantile(values, 0.25, nil, nil, "median_unbiased"),
    1 + 5 / 12, 1e-9)
end)

test("normal_unbiased interpolation", function()
  assert_near(numlua.quantile(values, 0.25, nil, nil, "normal_unbiased"),
    1.4375, 1e-9)
end)

test("new methods work in percentile and nanquantile", function()
  assert_near(numlua.percentile(values, 25, nil, nil, "hazen"),
    1.5, 1e-9)
  assert_near(numlua.nanquantile({ 1, 0 / 0, 2, 3, 4 }, 0.25, nil, nil,
    "normal_unbiased"):item(), 1.4375, 1e-9)
end)
