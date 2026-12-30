--
-- Compatibility modules: exceptions, dtypes, typing, lib.mixins.
--

local numlua = require("numlua")

test("exceptions module exposes AxisError and warning classes", function()
  local AxisError = numlua.exceptions.AxisError
  local err = AxisError(2, 1, "error")
  assert_eq(tostring(err), "error: axis 2 is out of bounds for array of dimension 1")
  assert_eq(err.axis, 2)
  assert_eq(err.ndim, 1)
  assert_eq(tostring(AxisError(-4, 2)), "axis -4 is out of bounds for array of dimension 2")
  assert_eq(tostring(AxisError("custom message", 2)), "custom message")
  local warning = numlua.exceptions.ComplexWarning("complex cast")
  assert_eq(tostring(warning), "complex cast")
  assert_eq(warning.name, "ComplexWarning")
  assert_true(tostring(numlua.exceptions.RankWarning()):match("Polyfit") ~= nil)
  assert_eq(tostring(numlua.exceptions.TooHardError("too hard")), "too hard")
  assert_eq(tostring(numlua.exceptions.DTypePromotionError("bad pair")), "bad pair")
  assert_error(function() AxisError(1.5, 2) end, "integer")
  assert_error(function() AxisError(1, -1) end, "ndim")
end)

test("dtypes module exposes concrete classes and metadata", function()
  local dtypes = numlua.dtypes
  assert_eq(dtypes.Float64DType(), "float64")
  assert_eq(dtypes.Float64DType.name, "float64")
  assert_eq(dtypes.Float64DType.kind, "f")
  assert_eq(dtypes.Float64DType.bits, 64)
  assert_eq(dtypes.Float64DType.itemsize, 8)
  assert_eq(tostring(dtypes.Float64DType), "Float64DType")
  assert_eq(dtypes.ByteDType(), "int8")
  assert_eq(dtypes.ShortDType(), "int16")
  assert_eq(dtypes.Complex128DType(), "complex128")
  assert_eq(dtypes.Complex64DType.bits, 64)
  assert_error(function() dtypes.NumberAbstractDType() end, "abstract")
  assert_error(function() dtypes.Float16DType() end, "not supported")
  assert_error(function() dtypes.UInt64DType() end, "not supported")
end)

test("register_dlpack_dtype stores and validates mappings", function()
  local dtypes = numlua.dtypes
  assert_eq(dtypes.register_dlpack_dtype({ 2, 64 }, "float64"), "float64")
  assert_eq(dtypes.register_dlpack_dtype({ 2, 64 }, dtypes.Float64DType),
    "float64")
  assert_eq(dtypes.register_dlpack_dtype({ 3, 128 },
    dtypes.Complex128DType), "complex128")
  assert_error(function()
    dtypes.register_dlpack_dtype({ 2, 64 }, "float32")
  end, "already registered")
  assert_error(function()
    dtypes.register_dlpack_dtype({ 2 }, "float64")
  end, "integer pair")
  assert_error(function()
    dtypes.register_dlpack_dtype({ 2, 64 }, "not-a-dtype")
  end, "unknown dtype")
end)

test("lib.mixins NDArrayOperatorsMixin dispatches operators", function()
  local mixin = numlua.lib.mixins.NDArrayOperatorsMixin
  local function box(value)
    local object = { value = value }
    function object.__array_ufunc__(self, operator, left, right)
      local left_value = type(left) == "table" and left.value or left
      local right_value = type(right) == "table" and right.value or right
      if operator == "add" then return left_value + right_value end
      if operator == "subtract" then return left_value - right_value end
      if operator == "multiply" then return left_value * right_value end
      if operator == "true_divide" then return left_value / right_value end
      if operator == "negative" then return -left_value end
      return nil
    end
    return setmetatable(object, mixin)
  end
  local a = box(6)
  assert_eq(a + 2, 8)
  assert_eq(2 + a, 8)
  assert_eq(a - 2, 4)
  assert_eq(2 * a, 12)
  assert_eq(a / 2, 3)
  assert_eq(-a, -6)
  local plain = setmetatable({}, mixin)
  assert_error(function() return plain + 1 end, "__array_ufunc__")
end)

test("typing module exposes annotation marker aliases", function()
  local typing = numlua.typing
  assert_eq(tostring(typing.ArrayLike), "ArrayLike")
  assert_eq(tostring(typing.DTypeLike), "DTypeLike")
  assert_eq(tostring(typing.NDArray), "NDArray")
  assert_true(typing.NBitDouble == typing.NBitDouble())
  assert_eq(tostring(typing.SupportsDType), "SupportsDType")
end)
