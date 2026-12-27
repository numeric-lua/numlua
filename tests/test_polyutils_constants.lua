--
-- polynomial.polynomial constants and polynomial.polyutils helpers.
--

local numlua = require("numlua")
local poly = numlua.polynomial.polynomial
local pu = numlua.polynomial.polyutils
local torch = require("torch")

test("polynomial.polynomial exposes basis constants", function()
  assert_eq(poly.polyzero:dtype(), "float64")
  assert_eq(poly.polyone:dtype(), "float64")
  assert_eq(poly.polyx:dtype(), "float64")
  assert_eq(poly.polydomain:dtype(), "float64")
  assert_tensor(poly.polyzero, { 0 })
  assert_tensor(poly.polyone, { 1 })
  assert_tensor(poly.polyx, { 0, 1 })
  assert_tensor(poly.polydomain, { -1, 1 })
  assert_shape(poly.polyzero, { 1 })
  assert_shape(poly.polyx, { 2 })
end)

test("polyutils.trimseq removes trailing zeros", function()
  assert_tensor(pu.trimseq({ 1, 2, 0, 0 }), { 1, 2 })
  assert_tensor(pu.trimseq({ 0, 0, 0 }), { 0 })
  local tensor = numlua.array({ 3, 4, 0 }, { dtype = "int64" })
  local trimmed = pu.trimseq(tensor)
  assert_eq(trimmed:dtype(), "int64")
  assert_tensor(trimmed, { 3, 4 })
  assert_tensor(pu.trimseq(numlua.array({}, { dtype = "float64" })),
    {})
  assert_error(function()
    pu.trimseq(numlua.array({ { 1, 2 } }))
  end, "1-D")
end)

test("polyutils.trimcoef trims small trailing coefficients", function()
  assert_tensor(pu.trimcoef({ 0, 0, 3, 0, 5, 0, 0 }), { 0, 0, 3, 0, 5 })
  assert_tensor(pu.trimcoef({ 0, 0, 1e-3, 0, 1e-5, 0, 0 }, 1e-3),
    { 0 })
  local values = numlua.array({ 1, 2, 0.001, 0 }, { dtype = "float64" })
  assert_tensor(pu.trimcoef(values, 1e-2), { 1, 2 })
  local zero = pu.trimcoef({ 0, 0, 0 })
  assert_shape(zero, { 1 })
  assert_near(zero:get(1), 0, 0)
  local complex_input = torch.complex(
    torch.tensor({ 3e-4, 1e-3, 5e-4, 2e-5 }, { dtype = "float64" }),
    torch.tensor({ 0, -1e-3, 0, 2e-5 }, { dtype = "float64" }))
  local complex_trimmed = pu.trimcoef(complex_input, 1e-3)
  assert_true(complex_trimmed:is_complex())
  assert_shape(complex_trimmed, { 2 })
  assert_error(function() pu.trimcoef({ 1, 2 }, -1) end,
    "non-negative")
  assert_error(function()
    pu.trimcoef(numlua.array({ { 1, 2 } }))
  end, "1-D")
end)

test("polyutils.getdomain finds real and complex bounds", function()
  local domain = pu.getdomain({ -5, -4, -1, 4 })
  assert_eq(domain:dtype(), "float64")
  assert_tensor(domain, { -5, 4 })
  local complex_points = torch.complex(
    torch.tensor({ -1, 0, 1 }, { dtype = "float64" }),
    torch.tensor({ -2, 0, 3 }, { dtype = "float64" }))
  local complex_domain = pu.getdomain(complex_points)
  assert_true(complex_domain:is_complex())
  assert_eq(complex_domain:dtype(), "complex128")
  assert_near(complex_domain:real():totable(), { -1, 1 }, 0)
  assert_near(complex_domain:imag():totable(), { -2, 3 }, 0)
  local single = pu.getdomain({ 7 })
  assert_tensor(single, { 7, 7 })
  assert_error(function() pu.getdomain({}) end, "non-empty")
  assert_error(function()
    pu.getdomain(numlua.array({ { 1, 2 } }))
  end, "1-D")
end)

test("polyutils mapparms/mapdomain apply linear domain maps", function()
  local offset, scale = pu.mapparms({ -1, 1 }, { -1, 1 })
  assert_near(offset, 0, 1e-9)
  assert_near(scale, 1, 1e-9)
  offset, scale = pu.mapparms({ 1, -1 }, { -1, 1 })
  assert_near(offset, 0, 1e-9)
  assert_near(scale, -1, 1e-9)
  offset, scale = pu.mapparms({ -1, 1 }, { 0, 2 * math.pi })
  assert_near(offset, math.pi, 1e-6)
  assert_near(scale, math.pi, 1e-6)
  local mapped = pu.mapdomain(
    numlua.array({ -1, -0.5, 0, 0.5, 1 }, { dtype = "float64" }),
    { -1, 1 }, { 0, 2 * math.pi })
  assert_eq(mapped:dtype(), "float64")
  assert_near(mapped:get(1), 0, 1e-9)
  assert_near(mapped:get(3), math.pi, 1e-9)
  assert_near(mapped:get(5), 2 * math.pi, 1e-9)
  local back = pu.mapdomain(mapped, { 0, 2 * math.pi }, { -1, 1 })
  assert_near(back:totable(), { -1, -0.5, 0, 0.5, 1 }, 1e-9)
  local complex_offset, complex_scale = pu.mapparms(
    torch.complex(torch.tensor({ -1, 1 }, { dtype = "float64" }),
      torch.tensor({ 0, 0 }, { dtype = "float64" })),
    torch.complex(torch.tensor({ 0, 2 }, { dtype = "float64" }),
      torch.tensor({ 0, 0 }, { dtype = "float64" })))
  assert_true(complex_offset:is_complex())
  assert_true(complex_scale:is_complex())
  assert_near(complex_offset:real():item(), 1, 1e-9)
  assert_near(complex_scale:real():item(), 1, 1e-9)
  assert_error(function()
    pu.mapparms({ -1 }, { 0, 1 })
  end, "two-element")
end)
