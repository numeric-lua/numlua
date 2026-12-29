--
-- Complex vecdot/vdot conjugation, polyutils series/format, and sqrtm.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("vecdot conjugates the first complex operand", function()
  local a = complex_from({ 1, 2 }, { 3, 4 })
  local b = complex_from({ 2, 1 }, { 1, 2 })
  local result = numlua.vecdot(a, b)
  assert_true(result:is_complex())
  assert_eq(result:dtype(), "complex128")
  assert_near(result:real():item(), 15, 1e-9)
  assert_near(result:imag():item(), -5, 1e-9)
  local alias = numlua.linalg.vecdot(a, b)
  assert_near(alias:real():item(), 15, 1e-9)
  assert_near(alias:imag():item(), -5, 1e-9)
  local matrix = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "float64" })
  assert_near(numlua.vecdot(matrix, matrix):totable(), { 5, 25 }, 1e-9)
end)

test("linalg.vdot conjugates the first complex operand", function()
  local a = complex_from({ 1, 2 }, { 3, 4 })
  local b = complex_from({ 2, 1 }, { 1, 2 })
  local result = numlua.linalg.vdot(a, b)
  assert_true(result:is_complex())
  assert_eq(result:dtype(), "complex128")
  assert_near(result:real():item(), 15, 1e-9)
  assert_near(result:imag():item(), -5, 1e-9)
  local matrix = complex_from({ { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } })
  local vector = complex_from({ 1, 2, 3, 4 }, { 0, 0, 0, 0 })
  local flattened = numlua.linalg.vdot(matrix, vector)
  assert_true(flattened:is_complex())
  assert_near(flattened:real():item(), 30, 1e-9)
  assert_near(flattened:imag():item(), -70, 1e-9)
end)

test("polyutils.as_series converts and trims coefficient lists", function()
  local pu = numlua.polynomial.polyutils
  local arrays = pu.as_series({ 1, { 2, 3 }, { 4, 0, 0 } })
  assert_eq(#arrays, 3)
  for index = 1, #arrays do
    assert_eq(arrays[index]:dim(), 1)
    assert_eq(arrays[index]:dtype(), "float64")
  end
  assert_tensor(arrays[1], { 1 })
  assert_tensor(arrays[2], { 2, 3 })
  assert_tensor(arrays[3], { 4 })
  local untrimmed = pu.as_series({ { 4, 0, 0 }, { 0, 0 } }, false)
  assert_shape(untrimmed[1], { 3 })
  assert_shape(untrimmed[2], { 2 })
  local trimmed_zero = pu.as_series({ { 0, 0 } })
  assert_tensor(trimmed_zero[1], { 0 })
  local complex_array = complex_from({ 1, 2 }, { 3, 4 })
  local complex_series = pu.as_series({ complex_array })
  assert_true(complex_series[1]:is_complex())
  assert_eq(complex_series[1]:dtype(), "complex128")
  assert_error(function() pu.as_series({ {} }) end, "empty")
  assert_error(function() pu.as_series({ { { 1 } } }) end, "not 1-d")
  assert_error(function() pu.as_series({ 1 }, "yes") end, "boolean")
end)

test("polyutils.format_float uses print options", function()
  local pu = numlua.polynomial.polyutils
  assert_true(type(pu.format_float(1.2345)) == "string")
  assert_near(tonumber(pu.format_float(1.2345)), 1.2345, 1e-9)
  local scientific = pu.format_float(1e9)
  assert_true(scientific:find("e", 1, true) ~= nil)
  local wrapped = pu.format_float(1e9, true)
  assert_true(wrapped:sub(1, 1) == "(" and wrapped:sub(-1) == ")")
  assert_eq(pu.format_float(0 / 0), "nan")
  assert_eq(pu.format_float(math.huge), "inf")
  local fixed = numlua.printoptions({ precision = 2, floatmode = "fixed" },
    function() return pu.format_float(1.25) end)
  assert_eq(fixed, "1.25")
  local plus = numlua.printoptions({ sign = "+", precision = 2 },
    function() return pu.format_float(2) end)
  assert_true(plus:sub(1, 1) == "+")
  assert_error(function() pu.format_float(1, "yes") end, "boolean")
end)

test("linalg.sqrtm computes matrix square roots", function()
  local matrix = numlua.array({ { 4, 0 }, { 0, 9 } },
    { dtype = "int64" })
  local root = numlua.linalg.sqrtm(matrix)
  assert_eq(root:dtype(), "float64")
  assert_shape(root, { 2, 2 })
  assert_near(root:real():totable(), { { 2, 0 }, { 0, 3 } }, 1e-9)
  local squared = root:matmul(root)
  assert_near(squared:totable(), { { 4, 0 }, { 0, 9 } }, 1e-9)
  local rotation = numlua.array({ { 0, -1 }, { 1, 0 } },
    { dtype = "float64" })
  local rotation_root = numlua.linalg.sqrtm(rotation)
  assert_true(not rotation_root:is_complex())
  local rotation_squared = rotation_root:matmul(rotation_root)
  assert_near(rotation_squared:totable(),
    { { 0, -1 }, { 1, 0 } }, 1e-9)
  local negative = numlua.array({ { -4, 0 }, { 0, 1 } },
    { dtype = "float64" })
  local complex_root = numlua.linalg.sqrtm(negative)
  assert_true(complex_root:is_complex())
  local negative_squared = complex_root:matmul(complex_root)
  assert_near(negative_squared:real():totable(),
    { { -4, 0 }, { 0, 1 } }, 1e-9)
  assert_near(negative_squared:imag():totable(),
    { { 0, 0 }, { 0, 0 } }, 1e-9)
  local batch = numlua.array({
    { { 4, 0 }, { 0, 9 } },
    { { 1, 0 }, { 0, 16 } },
  }, { dtype = "float64" })
  local batch_root = numlua.linalg.sqrtm(batch)
  assert_shape(batch_root, { 2, 2, 2 })
  assert_near(batch_root:get(2, 2, 2), 4, 1e-9)
  assert_error(function()
    numlua.linalg.sqrtm(numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
      { dtype = "float64" }))
  end, "square")
  local complex_matrix = complex_from({ { 1, 0 }, { 0, 4 } },
    { { 2, 0 }, { 0, 0 } })
  local complex_root = numlua.linalg.sqrtm(complex_matrix)
  assert_true(complex_root:is_complex())
  assert_eq(complex_root:dtype(), "complex128")
  assert_shape(complex_root, { 2, 2 })
  local complex_squared = complex_root:matmul(complex_root)
  assert_near(complex_squared:real():totable(),
    { { 1, 0 }, { 0, 4 } }, 1e-9)
  assert_near(complex_squared:imag():totable(),
    { { 2, 0 }, { 0, 0 } }, 1e-9)
end)
