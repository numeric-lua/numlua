--
-- Polynomial module fit full=true diagnostics.
--

local numlua = require("numlua")

local function check_full(fit, val, x, y, coefficients)
  local values, residuals, rank, singular, rcond = fit(x, y, 2,
    { full = true, rcond = 1e-12 })
  assert_near(values:totable(), coefficients, 1e-5)
  assert_shape(residuals, { 1 })
  assert_near(residuals:get(1), 0, 1e-5)
  assert_eq(rank:item(), 3)
  assert_shape(singular, { 3 })
  assert_eq(rcond, 1e-12)
  assert_eq(select("#", fit(x, y, 2)), 1)
  local default_values, default_residuals, default_rank, default_singular,
    default_rcond = fit(x, y, 2, { full = true })
  assert_eq(default_rcond, 1e-15)
  assert_eq(default_rank:item(), 3)
  assert_true(default_singular:numel() == 3)
  assert_true(default_residuals:numel() == 1)
  assert_error(function()
    fit(x, y, 2, { full = "yes" })
  end, "boolean")
end

test("chebfit full diagnostics", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = numlua.polynomial.chebyshev.chebval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.chebyshev.chebfit,
    "chebyshev", x, y, { 1, 2, 3 })
end)

test("legfit full diagnostics", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = numlua.polynomial.legendre.legval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.legendre.legfit,
    "legendre", x, y, { 1, 2, 3 })
end)

test("hermfit/hermefit full diagnostics", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = numlua.polynomial.hermite.hermval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.hermite.hermfit,
    "hermite", x, y, { 1, 2, 3 })
  local ye = {}
  for index = 1, #x do
    ye[index] = numlua.polynomial.hermite_e.hermeval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.hermite_e.hermefit,
    "hermite_e", x, ye, { 1, 2, 3 })
end)

test("lagfit full diagnostics", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = numlua.polynomial.laguerre.lagval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.laguerre.lagfit,
    "laguerre", x, y, { 1, 2, 3 })
end)

test("polynomial.polyfit full diagnostics", function()
  local x = { 0, 0.5, -0.5, 1 }
  local y = {}
  for index = 1, #x do
    y[index] = numlua.polynomial.polynomial.polyval(x[index],
      { 1, 2, 3 }):item()
  end
  check_full(numlua.polynomial.polynomial.polyfit,
    "polynomial", x, y, { 1, 2, 3 })
end)
