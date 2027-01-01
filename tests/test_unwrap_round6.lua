--
-- unwrap complex rejection/integer preservation, suppress_warnings, aliases.
--

local numlua = require("numlua")
local torch = require("torch")

test("unwrap rejects complex inputs", function()
  local z = torch.complex(torch.tensor({ 0, 1, 2 }, { dtype = "float64" }),
    torch.tensor({ 1, 2, 3 }, { dtype = "float64" }))
  assert_error(function() numlua.unwrap(z) end, "complex inputs")
  local real = numlua.unwrap(
    numlua.array({ 0, 1, 2, -1, 0 }, { dtype = "float64" }), nil, nil, 4)
  assert_near(real:totable(), { 0, 1, 2, 3, 4 }, 1e-9)
end)

test("unwrap preserves integer dtypes with integer periods", function()
  local values = { 0, 1, 2, -1, 0 }
  for _, dtype in ipairs({ "int8", "int32", "int64" }) do
    local input = numlua.array(values, { dtype = dtype })
    local result = numlua.unwrap(input, nil, nil, 4)
    assert_dtype(result, dtype)
    assert_near(result:totable(), { 0, 1, 2, 3, 4 }, 1e-9)
  end
  local promoted = numlua.unwrap(
    numlua.array(values, { dtype = "int64" }))
  assert_dtype(promoted, "float64")
  local single = numlua.unwrap(
    numlua.array({ 3 }, { dtype = "int32" }), nil, nil, 5)
  assert_dtype(single, "int32")
  assert_error(function()
    numlua.unwrap(numlua.array({ 0, 3 }, { dtype = "uint8" }), nil, nil, 8)
  end, "unsigned/bool")
  assert_error(function()
    numlua.unwrap(numlua.array({ false, true }, { dtype = "bool" }), nil,
      nil, 4)
  end, "unsigned/bool")
end)

test("testing.suppress_warnings scopes ignore filters and returns results",
  function()
    local value = numlua.testing.suppress_warnings(function(a)
      numlua.warnings.warn("suppressed warning")
      return a + 1
    end, 4)
    assert_eq(value, 5)
    assert_eq(#numlua.warnings._filters, 1)
    local records = {}
    local result = numlua.warnings.catch_warnings(function()
      numlua.warnings.simplefilter("always")
      numlua.warnings.warn("visible")
      return 3
    end, { records = records })
    assert_eq(result, 3)
    assert_eq(#records, 1)
    assert_error(function()
      numlua.testing.suppress_warnings(function()
        error("inner failure")
      end)
    end, "inner failure")
    assert_eq(#numlua.warnings._filters, 1)
    assert_error(function() numlua.testing.suppress_warnings(5) end,
      "function")
  end)

test("top-level byte_bounds aliases lib.array_utils.byte_bounds", function()
  local t = numlua.array({ 1, 2, 3, 4 }, { dtype = "float64" })
  local low, high = numlua.byte_bounds(t)
  assert_eq(high - low, 32)
  local lib_low, lib_high = numlua.lib.array_utils.byte_bounds(t)
  assert_eq(low, lib_low)
  assert_eq(high, lib_high)
  local view = t:narrow(1, 2, 2)
  local view_low, view_high = numlua.byte_bounds(view)
  assert_eq(view_low - low, 8)
  assert_eq(view_high - view_low, 16)
end)

test("top-level tracemalloc_domain mirrors lib metadata", function()
  assert_eq(numlua.tracemalloc_domain,
    numlua.lib.tracemalloc_domain)
  assert_eq(type(numlua.tracemalloc_domain), "number")
end)
