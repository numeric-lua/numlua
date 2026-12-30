--
-- 2-D cross, norm matrix semantics, float32 nextafter/spacing, svd compute_uv.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("cross supports 2-component vectors with batched axes", function()
  local value = numlua.cross({ 1, 2 }, { 3, 4 })
  assert_shape(value, {})
  assert_near(value:item(), -2, 1e-9)
  local rows = numlua.cross(
    numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
    numlua.array({ { 3, 4 }, { 1, 2 } }, { dtype = "float64" }), 2)
  assert_shape(rows, { 2 })
  assert_near(rows:totable(), { -2, 2 }, 1e-9)
  local columns = numlua.cross(
    numlua.array({ { 1, 3 }, { 2, 4 } }, { dtype = "float64" }),
    numlua.array({ { 3, 1 }, { 4, 2 } }, { dtype = "float64" }), 1)
  assert_shape(columns, { 2 })
  assert_near(columns:totable(), { -2, 2 }, 1e-9)
  local a = complex_from({ 1, 2 }, { 1, 0 })
  local b = complex_from({ 3, 4 }, { 0, 1 })
  local complex_cross = numlua.cross(a, b)
  assert_true(complex_cross:is_complex())
  assert_near(complex_cross:real():item(), -3, 1e-9)
  assert_near(complex_cross:imag():item(), 5, 1e-9)
  assert_error(function()
    numlua.cross(numlua.zeros(2), numlua.zeros(3))
  end, "length 2 or 3")
end)

test("linalg.norm uses matrix semantics when dim is omitted", function()
  local matrix = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })
  assert_near(numlua.linalg.norm(matrix):item(), math.sqrt(30), 1e-9)
  assert_near(numlua.linalg.norm(matrix, "fro"):item(), math.sqrt(30), 1e-9)
  assert_near(numlua.linalg.norm(matrix, 1):item(), 6, 1e-9)
  assert_near(numlua.linalg.norm(matrix, math.huge):item(), 7, 1e-9)
  local spectral = numlua.linalg.norm(matrix, 2)
  assert_near(spectral:item(), numlua.linalg.matrix_norm(matrix, 2):item(),
    1e-9)
  local nuclear = numlua.linalg.norm(matrix, "nuc")
  assert_near(nuclear:item(), numlua.linalg.matrix_norm(matrix, "nuc"):item(),
    1e-9)
  local vector = numlua.array({ 3, 4 }, { dtype = "float64" })
  assert_near(numlua.linalg.norm(vector, 2):item(), 5, 1e-9)
  local batch = numlua.zeros(2, 2, 2)
  assert_shape(numlua.linalg.norm(batch), { 2 })
  assert_error(function() numlua.linalg.norm(vector, "fro") end,
    "two-axis")
end)

test("nextafter preserves float32 and promotes weak scalar dtype", function()
  local x = numlua.array({ 1, 0, -1 }, { dtype = "float32" })
  local y = numlua.array({ 2, 0, -2 }, { dtype = "float32" })
  local result = numlua.nextafter(x, y)
  assert_eq(result:dtype(), "float32")
  assert_near(result:get(1), 1 + 2 ^ -23, 1e-9)
  assert_eq(result:get(2), 0)
  assert_near(result:get(3), -1 - 2 ^ -23, 1e-9)
  local scalar_target = numlua.nextafter(
    numlua.array({ 1 }, { dtype = "float32" }), 2)
  assert_eq(scalar_target:dtype(), "float32")
  assert_near(scalar_target:get(1), 1 + 2 ^ -23, 1e-9)
  local zero = numlua.nextafter(
    numlua.array({ 0 }, { dtype = "float32" }),
    numlua.array({ 1 }, { dtype = "float32" }))
  assert_near(zero:get(1), 2 ^ -149, 1e-50)
  assert_near(numlua.nextafter(1, 2) - 1, 2 ^ -52, 1e-20)
  assert_error(function()
    numlua.nextafter(numlua.array({ 1 }, { dtype = "int64" }), 2)
  end, "float16")
end)

test("spacing preserves float32 and float64 dtypes", function()
  local single = numlua.spacing(
    numlua.array({ 1, -1, 0 }, { dtype = "float32" }))
  assert_eq(single:dtype(), "float32")
  assert_near(single:get(1), 2 ^ -23, 1e-15)
  assert_near(single:get(2), -(2 ^ -23), 1e-15)
  assert_near(single:get(3), 2 ^ -149, 1e-50)
  local double = numlua.spacing(
    numlua.array({ 1, 0 }, { dtype = "float64" }))
  assert_eq(double:dtype(), "float64")
  assert_near(double:get(1), 2 ^ -52, 1e-20)
  assert_near(double:get(2), 2 ^ -1074, 1e-320)
  assert_near(numlua.spacing(1), 2 ^ -52, 1e-20)
  assert_error(function()
    numlua.spacing(numlua.array({ 1 }, { dtype = "int64" }))
  end, "float16")
end)

test("linalg.svd supports compute_uv=false", function()
  local matrix = numlua.array({ { 3, 0 }, { 0, 4 } }, { dtype = "float64" })
  local singular = numlua.linalg.svd(matrix, false, false)
  assert_shape(singular, { 2 })
  assert_near(singular:get(1), 4, 1e-9)
  assert_near(singular:get(2), 3, 1e-9)
  local rectangular = numlua.array({ { 1, 0, 0 }, { 0, 2, 0 } },
    { dtype = "float64" })
  local rect_singular = numlua.linalg.svd(rectangular, true, false)
  assert_shape(rect_singular, { 2 })
  assert_near(rect_singular:get(1), 2, 1e-9)
  assert_near(rect_singular:get(2), 1, 1e-9)
  local complex_matrix = complex_from({ { 3, 0 }, { 0, 4 } },
    { { 0, 0 }, { 0, 0 } })
  local complex_singular = numlua.linalg.svd(complex_matrix, false, false)
  assert_shape(complex_singular, { 2 })
  assert_near(complex_singular:get(1), 4, 1e-9)
  assert_error(function() numlua.linalg.svd(matrix, false, "bad") end,
    "compute_uv")
end)
