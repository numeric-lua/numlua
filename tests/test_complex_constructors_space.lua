--
-- Complex full/full_like, eye/identity, logspace, geomspace, arange.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function complex_scalar(real, imag)
  return complex_from(real, imag)
end

test("full/full_like accept complex scalar fill values", function()
  local fill = complex_scalar(2, 3)
  local values = numlua.full({ 2, 2 }, fill)
  assert_true(values:is_complex())
  assert_eq(values:dtype(), "complex128")
  assert_shape(values, { 2, 2 })
  assert_near(values:real():totable(), { { 2, 2 }, { 2, 2 } }, 1e-9)
  assert_near(values:imag():totable(), { { 3, 3 }, { 3, 3 } }, 1e-9)
  local small = numlua.full({ 2 }, fill, { dtype = "complex64" })
  assert_eq(small:dtype(), "complex64")
  local proto = numlua.array({ 1, 2 }, { dtype = "complex128" })
  local like = numlua.full_like(proto, fill)
  assert_true(like:is_complex())
  assert_eq(like:dtype(), "complex128")
  assert_near(like:imag():totable(), { 3, 3 }, 1e-9)
  local real_proto = numlua.array({ 1, 2 }, { dtype = "float64" })
  local promoted = numlua.full_like(real_proto, fill)
  assert_true(promoted:is_complex())
  assert_eq(promoted:dtype(), "complex128")
  local scalar = numlua.full_like(numlua.array({ 1 }, { dtype = "complex64" }),
    complex_scalar(1, 2))
  assert_eq(scalar:dtype(), "complex64")
  assert_error(function() numlua.full({ 2 }, "bad") end, "numeric")
end)

test("eye/identity support complex dtypes and offsets", function()
  local identity = numlua.eye(3, { dtype = "complex128" })
  assert_true(identity:is_complex())
  assert_eq(identity:dtype(), "complex128")
  assert_shape(identity, { 3, 3 })
  assert_near(identity:real():totable(),
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }, 1e-9)
  assert_near(identity:imag():abs():sum():item(), 0, 1e-9)
  local shifted = numlua.eye(3, 3, { k = 1, dtype = "complex64" })
  assert_eq(shifted:dtype(), "complex64")
  assert_near(shifted:real():totable(),
    { { 0, 1, 0 }, { 0, 0, 1 }, { 0, 0, 0 } }, 1e-9)
  local square = numlua.identity(2, { dtype = "complex128" })
  assert_true(square:is_complex())
  assert_shape(square, { 2, 2 })
  assert_error(function() numlua.eye(2, { dtype = "complex128", k = 1.5 }) end,
    "integer")
end)

test("logspace supports complex exponents", function()
  local values = numlua.logspace(complex_scalar(0, 0),
    complex_scalar(1, 1), 2)
  assert_true(values:is_complex())
  assert_eq(values:dtype(), "complex128")
  assert_shape(values, { 2 })
  assert_near(values:real():get(1), 1, 1e-9)
  assert_near(values:imag():get(1), 0, 1e-9)
  local log10 = math.log(10)
  assert_near(values:real():get(2), 10 * math.cos(log10), 1e-9)
  assert_near(values:imag():get(2), 10 * math.sin(log10), 1e-9)
  local no_endpoint = numlua.logspace(complex_scalar(0, 0),
    complex_scalar(2, 0), 2, { endpoint = false })
  assert_near(no_endpoint:real():totable(), { 1, 10 }, 1e-9)
  assert_near(no_endpoint:imag():totable(), { 0, 0 }, 1e-9)
  local small = numlua.logspace(complex_scalar(0, 0),
    complex_scalar(1, 0), 2, { dtype = "complex64" })
  assert_eq(small:dtype(), "complex64")
  local empty = numlua.logspace(complex_scalar(0, 0),
    complex_scalar(1, 0), 0)
  assert_true(empty:is_complex())
  assert_shape(empty, { 0 })
  assert_error(function()
    numlua.logspace(complex_scalar(0 / 0, 0), complex_scalar(1, 0), 2)
  end, "finite")
end)

test("geomspace supports complex endpoints", function()
  local values = numlua.geomspace(complex_scalar(1, 0),
    complex_scalar(0, 1), 3)
  assert_true(values:is_complex())
  assert_eq(values:dtype(), "complex128")
  assert_shape(values, { 3 })
  assert_near(values:real():totable(), { 1, math.sqrt(0.5), 0 }, 1e-9)
  assert_near(values:imag():totable(), { 0, math.sqrt(0.5), 1 }, 1e-9)
  local no_endpoint = numlua.geomspace(complex_scalar(1, 0),
    complex_scalar(4, 0), 2, { endpoint = false })
  assert_near(no_endpoint:real():totable(), { 1, 2 }, 1e-9)
  assert_near(no_endpoint:imag():totable(), { 0, 0 }, 1e-9)
  local small = numlua.geomspace(complex_scalar(1, 0),
    complex_scalar(1, 1), 2, { dtype = "complex64" })
  assert_eq(small:dtype(), "complex64")
  local empty = numlua.geomspace(complex_scalar(1, 0),
    complex_scalar(2, 0), 0)
  assert_shape(empty, { 0 })
  assert_error(function()
    numlua.geomspace(complex_scalar(0, 0), complex_scalar(1, 0), 2)
  end, "non-zero")
end)

test("arange supports complex scalar ranges and validates length", function()
  local line = numlua.arange(complex_scalar(0, 0), complex_scalar(4, 0),
    complex_scalar(1, 0))
  assert_true(line:is_complex())
  assert_eq(line:dtype(), "complex128")
  assert_near(line:real():totable(), { 0, 1, 2, 3 }, 1e-9)
  assert_near(line:imag():totable(), { 0, 0, 0, 0 }, 1e-9)
  local imaginary = numlua.arange(0, complex_scalar(0, 4),
    complex_scalar(0, 1))
  assert_true(imaginary:is_complex())
  assert_near(imaginary:real():totable(), { 0, 0, 0, 0 }, 1e-9)
  assert_near(imaginary:imag():totable(), { 0, 1, 2, 3 }, 1e-9)
  local stepped = numlua.arange(complex_scalar(0, 0),
    complex_scalar(10, 0), 2)
  assert_near(stepped:real():totable(), { 0, 2, 4, 6, 8 }, 1e-9)
  local diagonal = numlua.arange(complex_scalar(1, 2),
    complex_scalar(5, 6), complex_scalar(2, 2))
  assert_near(diagonal:real():totable(), { 1, 3 }, 1e-9)
  assert_near(diagonal:imag():totable(), { 2, 4 }, 1e-9)
  local small = numlua.arange(complex_scalar(0, 0), complex_scalar(4, 0),
    1, { dtype = "complex64" })
  assert_eq(small:dtype(), "complex64")
  assert_error(function()
    numlua.arange(0, complex_scalar(4, 4), 2)
  end, "imaginary")
  assert_error(function()
    numlua.arange(complex_scalar(0, 0), complex_scalar(4, 0),
      complex_scalar(0, 0))
  end, "zero")
end)
