--
-- where(condition), ix_, finfo/iinfo, min_scalar_type.
--

local numlua = require("numlua")

test("where with only a condition returns coordinates", function()
  local rows, cols = numlua.where({ { 0, 1 }, { 2, 0 } })
  assert_tensor(rows, { 1, 2 })
  assert_tensor(cols, { 2, 1 })
end)

test("ix_ builds open meshes", function()
  local rows, cols = numlua.ix_({ 1, 2 }, { 10, 20, 30 })
  assert_shape(rows, { 2, 1 })
  assert_shape(cols, { 1, 3 })
end)

test("finfo reports floating limits", function()
  local info = numlua.finfo("float32")
  assert_eq(info.bits, 32)
  assert_near(info.eps, 2 ^ -23, 0)
  assert_true(info.max > 3e38)
  assert_eq(info.min, -info.max)
end)

test("iinfo reports integer limits", function()
  local info = numlua.iinfo("int16")
  assert_eq(info.bits, 16)
  assert_eq(info.min, -32768)
  assert_eq(info.max, 32767)
end)

test("min_scalar_type picks small dtypes", function()
  assert_eq(numlua.min_scalar_type(1), "uint8")
  assert_eq(numlua.min_scalar_type(-1), "int8")
  assert_eq(numlua.min_scalar_type(1000), "int32")
  assert_eq(numlua.min_scalar_type(1.5), "float32")
end)
