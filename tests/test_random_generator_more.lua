--
-- Additional Generator distribution wrappers.
--

local numlua = require("numlua")

test("Generator gamma/chisquare/exponential methods", function()
  local rng = numlua.random.default_rng(101)
  local sg = rng:standard_gamma(2, { 4 })
  assert_shape(sg, { 4 })
  local exp = rng:standard_exponential({ 3 })
  for _, value in ipairs(exp:totable()) do assert_true(value >= 0) end
  local chi = rng:chisquare(3, { 4 })
  assert_shape(chi, { 4 })
  for _, value in ipairs(chi:totable()) do assert_true(value >= 0) end
end)

test("Generator logistic/laplace/rayleigh/gumbel/cauchy/t/f methods", function()
  local rng = numlua.random.default_rng(102)
  assert_shape(rng:logistic(1, 2, { 3 }), { 3 })
  assert_shape(rng:laplace(1, 2, { 3 }), { 3 })
  local rayleigh = rng:rayleigh(2, { 3 })
  for _, value in ipairs(rayleigh:totable()) do assert_true(value >= 0) end
  assert_shape(rng:gumbel(0, 1, { 3 }), { 3 })
  assert_shape(rng:standard_cauchy({ 3 }), { 3 })
  assert_shape(rng:standard_t(4, { 3 }), { 3 })
  local fval = rng:f(4, 5, { 3 })
  for _, value in ipairs(fval:totable()) do assert_true(value >= 0) end
end)

test("Generator pareto/weibull/lognormal/triangular/vonmises/wald/power", function()
  local rng = numlua.random.default_rng(103)
  local pareto = rng:pareto(2, { 3 })
  for _, value in ipairs(pareto:totable()) do assert_true(value >= 1) end
  local weibull = rng:weibull(2, { 3 })
  for _, value in ipairs(weibull:totable()) do assert_true(value >= 0) end
  local lognormal = rng:lognormal(0, 1, { 3 })
  for _, value in ipairs(lognormal:totable()) do assert_true(value > 0) end
  local tri = rng:triangular(0, 0.5, 1, { 3 })
  for _, value in ipairs(tri:totable()) do
    assert_true(value >= 0 and value <= 1)
  end
  assert_shape(rng:vonmises(0, 1, { 3 }), { 3 })
  local wald = rng:wald(1, 2, { 3 })
  for _, value in ipairs(wald:totable()) do assert_true(value > 0) end
  local power = rng:power(2, { 3 })
  for _, value in ipairs(power:totable()) do
    assert_true(value >= 0 and value <= 1)
  end
end)

test("Generator multivariate distribution methods", function()
  local rng = numlua.random.default_rng(104)
  local dir = rng:dirichlet({ 1, 2, 3 }, { 2 })
  assert_shape(dir, { 2, 3 })
  for row = 1, 2 do
    assert_near(dir:get(row, 1) + dir:get(row, 2) + dir:get(row, 3), 1,
      1e-9)
  end
  local multi = rng:multinomial(5, { 0.2, 0.3, 0.5 }, { 2 })
  assert_shape(multi, { 2, 3 })
  assert_eq(multi:sum(2):get(1), 5)
  local mvn = rng:multivariate_normal({ 0, 0 }, { { 1, 0 }, { 0, 1 } },
    { 3 })
  assert_shape(mvn, { 3, 2 })
  local mh = rng:multivariate_hypergeometric({ 2, 2 }, 2, { 4 })
  assert_shape(mh, { 4, 2 })
  assert_eq(mh:sum(2):get(1), 2)
end)

test("Generator hypergeometric/zipf/discrete/noncentral methods", function()
  local rng = numlua.random.default_rng(105)
  local hyper = rng:hypergeometric(5, 5, 4, { 3 })
  assert_shape(hyper, { 3 })
  for _, value in ipairs(hyper:totable()) do
    assert_true(value >= 0 and value <= 4)
  end
  assert_shape(rng:zipf(2, { 3 }), { 3 })
  assert_shape(rng:logseries(0.5, { 3 }), { 3 })
  local nb = rng:negative_binomial(2, 0.5, { 3 })
  for _, value in ipairs(nb:totable()) do assert_true(value >= 0) end
  assert_shape(rng:noncentral_chisquare(2, 1, { 3 }), { 3 })
  assert_shape(rng:noncentral_f(2, 3, 1, { 3 }), { 3 })
  local ri = rng:random_integers(1, 3, { 3 })
  for _, value in ipairs(ri:totable()) do
    assert_true(value >= 1 and value <= 3)
  end
  local tomax = rng:tomaxint({ 2 })
  assert_eq(tomax:dtype(), "int64")
  assert_true(tomax:get(1) >= 0)
end)
