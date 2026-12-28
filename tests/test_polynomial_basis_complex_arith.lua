--
-- Complex add/sub/trim/mulx support for polynomial basis classes.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function check_basis(add, sub, mulx, trim, val)
  local a = complex_from({ 1, 2 }, { 3, 4 })
  local b = complex_from({ 2, 1 }, { 0, 1 })
  local added = add(a, b)
  assert_true(added:is_complex())
  assert_eq(added:dtype(), "complex128")
  assert_near(added:real():totable(), { 3, 3 }, 1e-9)
  assert_near(added:imag():totable(), { 3, 5 }, 1e-9)
  local subtracted = sub(a, b)
  assert_true(subtracted:is_complex())
  assert_near(subtracted:real():totable(), { -1, 1 }, 1e-9)
  assert_near(subtracted:imag():totable(), { 3, 3 }, 1e-9)
  local trimmed = trim(complex_from({ 1, 2, 0 }, { 0, 1, 0 }), 0)
  assert_true(trimmed:is_complex())
  assert_shape(trimmed, { 2 })
  assert_near(trimmed:imag():get(2), 1, 1e-9)
  local multiplied = mulx(a)
  assert_true(multiplied:is_complex())
  assert_shape(multiplied, { 3 })
  local point = complex_from({ 2 }, { 1 })
  local lhs = point:mul(val(point, a))
  local rhs = val(point, multiplied)
  assert_near(rhs:real():get(1), lhs:real():get(1), 1e-9)
  assert_near(rhs:imag():get(1), lhs:imag():get(1), 1e-9)
  local zero = mulx(complex_from({ 0 }, { 0 }))
  assert_true(zero:is_complex())
  assert_shape(zero, { 1 })
  local empty = torch.complex(
    torch.tensor({}, { dtype = "float64" }),
    torch.tensor({}, { dtype = "float64" }))
  assert_error(function() trim(empty, 0) end, "empty")
end

test("Chebyshev complex add/sub/trim/mulx", function()
  check_basis(numlua.polynomial.chebyshev.chebadd,
    numlua.polynomial.chebyshev.chebsub,
    numlua.polynomial.chebyshev.chebmulx,
    numlua.polynomial.chebyshev.chebtrim,
    numlua.polynomial.chebyshev.chebval)
end)

test("Legendre complex add/sub/trim/mulx", function()
  check_basis(numlua.polynomial.legendre.legadd,
    numlua.polynomial.legendre.legsub,
    numlua.polynomial.legendre.legmulx,
    numlua.polynomial.legendre.legtrim,
    numlua.polynomial.legendre.legval)
end)

test("Hermite complex add/sub/trim/mulx", function()
  check_basis(numlua.polynomial.hermite.hermadd,
    numlua.polynomial.hermite.hermsub,
    numlua.polynomial.hermite.hermmulx,
    numlua.polynomial.hermite.hermtrim,
    numlua.polynomial.hermite.hermval)
end)

test("HermiteE complex add/sub/trim/mulx", function()
  check_basis(numlua.polynomial.hermite_e.hermeadd,
    numlua.polynomial.hermite_e.hermesub,
    numlua.polynomial.hermite_e.hermemulx,
    numlua.polynomial.hermite_e.hermetrim,
    numlua.polynomial.hermite_e.hermeval)
end)

test("Laguerre complex add/sub/trim/mulx", function()
  check_basis(numlua.polynomial.laguerre.lagadd,
    numlua.polynomial.laguerre.lagsub,
    numlua.polynomial.laguerre.lagmulx,
    numlua.polynomial.laguerre.lagtrim,
    numlua.polynomial.laguerre.lagval)
end)
