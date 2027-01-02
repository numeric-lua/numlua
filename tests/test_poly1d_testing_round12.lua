--
-- poly1d complex assignment/division and testing timing/env/temp helpers.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_vector(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("poly1d supports complex coefficient assignment and scalar division",
  function()
    local polynomial = numlua.poly1d(complex_vector({ 1, 2 }, { 3, 4 }))
    polynomial[0] = { 5, 6 }
    assert_true(polynomial._c:is_complex())
    assert_near(polynomial._c:real():totable(), { 1, 5 }, 1e-9)
    assert_near(polynomial._c:imag():totable(), { 3, 6 }, 1e-9)
    polynomial[2] = { 7, 8 }
    assert_shape(polynomial._c, { 3 })
    assert_near(polynomial._c:real():totable(), { 7, 1, 5 }, 1e-9)
    assert_near(polynomial._c:imag():totable(), { 8, 3, 6 }, 1e-9)
    local real_poly = numlua.poly1d({ 1, 2 })
    real_poly[1] = { 3, 4 }
    assert_true(real_poly._c:is_complex())
    assert_eq(real_poly._c:dtype(), "complex128")
    local quotient = 2 / polynomial
    assert_shape(quotient._c, { 3 })
    assert_true(quotient._c:is_complex())
    local quotient64 = 2 / numlua.poly1d(
      complex_vector({ 1, 2 }, { 3, 4 }, "float32"))
    assert_true(quotient64._c:is_complex())
    assert_eq(quotient64._c:dtype(), "complex64")
    assert_error(function()
      real_poly[0] = { 1, "bad" }
    end, "complex pair")
  end)

test("jiffies and memusage return positive numeric diagnostics", function()
  local ticks = numlua.testing.jiffies()
  assert_eq(type(ticks), "number")
  assert_true(ticks >= 0)
  local memory = numlua.testing.memusage()
  assert_eq(type(memory), "number")
  assert_true(memory > 0)
end)

test("measure runs code strings repeatedly and reports elapsed time",
  function()
    _G.__numlua_measure_counter = 0
    local elapsed = numlua.testing.measure(
      "__numlua_measure_counter = __numlua_measure_counter + 1", 3)
    assert_eq(_G.__numlua_measure_counter, 3)
    assert_eq(type(elapsed), "number")
    assert_true(elapsed >= 0)
    _G.__numlua_measure_counter = nil
    assert_error(function()
      numlua.testing.measure("this is not lua")
    end, "syntax error")
    assert_error(function()
      numlua.testing.measure("return 1", 0)
    end, "positive integer")
    assert_error(function() numlua.testing.measure(5) end, "string")
  end)

test("runstring executes code in a provided environment table", function()
  local environment = { initial = 3 }
  local result = numlua.testing.runstring(
    "answer = math.max(initial, 7) + 1; label = string.upper('ok')",
    environment)
  assert_eq(result, nil)
  assert_eq(environment.answer, 8)
  assert_eq(environment.label, "OK")
  assert_eq(numlua.testing.runstring("x = 1", environment), nil)
  assert_eq(environment.x, 1)
  assert_error(function()
    numlua.testing.runstring("bad syntax !", {})
  end, "syntax error")
  assert_error(function()
    numlua.testing.runstring("x = 1", 5)
  end, "table")
end)

test("temppath and clear_and_catch_warnings scope resources", function()
  local seen_path, existed_during
  local returned = numlua.testing.temppath(function(path)
    seen_path = path
    local handle = assert(io.open(path, "w"))
    handle:write("data")
    handle:close()
    local check = io.open(path, "r")
    existed_during = check ~= nil
    if check ~= nil then check:close() end
    return "kept", 42
  end)
  assert_eq(returned, "kept")
  assert_true(existed_during)
  assert_eq(io.open(seen_path, "r"), nil)
  assert_error(function()
    numlua.testing.temppath(function() error("cleanup") end)
  end, "cleanup")
  local value, records = numlua.testing.clear_and_catch_warnings(function()
    numlua.warnings.simplefilter("always")
    numlua.warnings.warn("captured warning")
    return 5
  end, { record = true })
  assert_eq(value, 5)
  assert_eq(#records, 1)
  assert_eq(#numlua.warnings._filters, 1)
  assert_error(function()
    numlua.testing.clear_and_catch_warnings(5)
  end, "function")
end)
