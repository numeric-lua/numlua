--
-- Complex clip, weighted histogram family, and linspace.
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

test("clip uses lexicographic ordering for complex arrays and bounds", function()
  local values = complex_from({ 0, 1, 2, 3 }, { 0, 5, 0, -5 })
  local lower = complex_scalar(1, 0)
  local upper = complex_scalar(2, 5)
  local clipped = numlua.clip(values, lower, upper)
  assert_true(clipped:is_complex())
  assert_eq(clipped:dtype(), "complex128")
  assert_near(clipped:real():totable(), { 1, 1, 2, 2 }, 1e-9)
  assert_near(clipped:imag():totable(), { 0, 5, 0, 5 }, 1e-9)
  local scalar_bounds = numlua.clip(values, 1, 2)
  assert_true(scalar_bounds:is_complex())
  assert_near(scalar_bounds:real():totable(), { 1, 1, 2, 2 }, 1e-9)
  assert_near(scalar_bounds:imag():totable(), { 0, 5, 0, 0 }, 1e-9)
  local tensor_bounds = numlua.clip(values,
    complex_from({ 1 }, { 0 }), complex_from({ 2 }, { 5 }))
  assert_true(tensor_bounds:is_complex())
  assert_near(tensor_bounds:imag():totable(), { 0, 5, 0, 5 }, 1e-9)
  assert_error(function() numlua.clip(values, nil, upper) end,
    "minimum")
end)

test("histogram preserves complex weights and density normalization", function()
  local values = numlua.array({ 0, 1, 2, 3 }, { dtype = "float64" })
  local weights = complex_from({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local counts, edges = numlua.histogram(values, { bins = 2, weights = weights })
  assert_true(counts:is_complex())
  assert_eq(counts:dtype(), "complex128")
  assert_shape(counts, { 2 })
  assert_near(counts:real():totable(), { 3, 7 }, 1e-9)
  assert_near(counts:imag():totable(), { 30, 70 }, 1e-9)
  assert_near(edges:totable(), { 0, 1.5, 3 }, 1e-9)
  local density = numlua.histogram(values, {
    bins = 2, weights = weights, density = true,
  })
  assert_true(density:is_complex())
  assert_shape(density, { 2 })
  assert_near(density:real():totable(), { 0.2, 7 / 15 }, 1e-9)
  assert_near(density:imag():totable(), { 0, 0 }, 1e-9)
  local small = numlua.histogram(values, {
    bins = 2, weights = complex_from({ 1, 2, 3, 4 }, { 10, 20, 30, 40 },
      "float32"),
  })
  assert_eq(small:dtype(), "complex64")
  assert_error(function()
    numlua.histogram(values, { bins = 2, weights = { 1, 2 } })
  end, "match")
end)

test("histogram2d preserves complex weights", function()
  local values = numlua.array({ 0, 1, 2, 3 }, { dtype = "float64" })
  local weights = complex_from({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local counts = numlua.histogram2d(values, values,
    { bins = 2, weights = weights })
  assert_true(counts:is_complex())
  assert_eq(counts:dtype(), "complex128")
  assert_shape(counts, { 2, 2 })
  assert_near(counts:real():totable(), { { 3, 0 }, { 0, 3 } }, 1e-9)
  assert_near(counts:imag():totable(), { { 30, 0 }, { 0, 30 } }, 1e-9)
  local density = numlua.histogram2d(values, values, {
    bins = 2, weights = weights, density = true,
  })
  assert_true(density:is_complex())
  assert_shape(density, { 2, 2 })
  assert_error(function()
    numlua.histogram2d(values, values, {
      bins = 2, weights = complex_from({ 0, 0, 0, 0 }, { 0, 0, 0, 0 }),
      density = true,
    })
  end, "non-zero")
end)

test("histogramdd preserves complex weights", function()
  local samples = numlua.array({ { 0, 0 }, { 1, 1 }, { 2, 2 }, { 3, 3 } },
    { dtype = "float64" })
  local weights = complex_from({ 1, 2, 3, 4 }, { 10, 20, 30, 40 })
  local counts = numlua.histogramdd(samples,
    { bins = 2, weights = weights })
  assert_true(counts:is_complex())
  assert_eq(counts:dtype(), "complex128")
  assert_shape(counts, { 2, 2 })
  assert_near(counts:real():totable(), { { 3, 0 }, { 0, 3 } }, 1e-9)
  assert_near(counts:imag():totable(), { { 30, 0 }, { 0, 30 } }, 1e-9)
  assert_true(counts:is_complex())
  local density = numlua.histogramdd(samples, {
    bins = 2, weights = weights, density = true,
  })
  assert_true(density:is_complex())
  assert_shape(density, { 2, 2 })
  assert_error(function()
    numlua.histogramdd(samples, {
      bins = 2, weights = complex_from({ 0, 0, 0, 0 }, { 0, 0, 0, 0 }),
      density = true,
    })
  end, "non-zero")
end)

test("linspace supports complex endpoints and steps", function()
  local start, stop = complex_scalar(1, 2), complex_scalar(3, 6)
  local line = numlua.linspace(start, stop, 3)
  assert_true(line:is_complex())
  assert_eq(line:dtype(), "complex128")
  assert_shape(line, { 3 })
  assert_near(line:real():totable(), { 1, 2, 3 }, 1e-9)
  assert_near(line:imag():totable(), { 2, 4, 6 }, 1e-9)
  local line_no_endpoint, step = numlua.linspace(start, stop, 2,
    { endpoint = false, retstep = true })
  assert_true(line_no_endpoint:is_complex())
  assert_near(line_no_endpoint:real():totable(), { 1, 2 }, 1e-9)
  assert_near(line_no_endpoint:imag():totable(), { 2, 4 }, 1e-9)
  assert_true(step:is_complex())
  assert_near(step:real():item(), 1, 1e-9)
  assert_near(step:imag():item(), 2, 1e-9)
  local small = numlua.linspace(start, stop, 2, { dtype = "complex64" })
  assert_eq(small:dtype(), "complex64")
  local empty = numlua.linspace(start, stop, 0)
  assert_true(empty:is_complex())
  assert_shape(empty, { 0 })
  assert_error(function()
    numlua.linspace(complex_scalar(0 / 0, 1), stop, 2)
  end, "finite")
end)
