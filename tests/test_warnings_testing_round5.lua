--
-- warnings module and testing assert_warns/assert_no_warnings/compare.
--

local numlua = require("numlua")

test("warnings core filters, formatting, and error action", function()
  local warnings = numlua.warnings
  local previous_show = warnings.showwarning
  local shown = {}
  warnings.showwarning = function(message, category, filename, lineno)
    shown[#shown + 1] = { message = message, category = category,
      filename = filename, lineno = lineno }
  end
  warnings.resetwarnings()
  warnings.filterwarnings("always", "hello")
  warnings.warn("hello world", "TestWarning", 1,
    { filename = "sample.lua", lineno = 12 })
  assert_eq(#shown, 1)
  assert_eq(shown[1].message, "hello world")
  assert_eq(shown[1].category, "TestWarning")
  assert_eq(shown[1].filename, "sample.lua")
  assert_eq(shown[1].lineno, 12)
  local formatted = warnings.formatwarning("oops", "Warn", "f.lua", 9)
  assert_true(formatted:find("f.lua:9: Warn: oops", 1, true) ~= nil)
  warnings.simplefilter("ignore")
  warnings.warn("hello again", "TestWarning", 1,
    { filename = "sample.lua", lineno = 12 })
  assert_eq(#shown, 1)
  warnings.filterwarnings("error", "bad")
  assert_error(function()
    warnings.warn("bad thing", "TestWarning", 1,
      { filename = "sample.lua", lineno = 13 })
  end, "bad thing")
  warnings.resetwarnings()
  warnings.showwarning = previous_show
  assert_error(function() warnings.filterwarnings("bogus") end, "action")
  assert_error(function() warnings.warn("x", "W", 0) end, "stacklevel")
end)

test("catch_warnings scopes filters and records warnings", function()
  local warnings = numlua.warnings
  warnings.resetwarnings()
  local result, records = warnings.catch_warnings(function()
    warnings.simplefilter("always")
    warnings.warn("captured one", "CaptureWarning", 1,
      { filename = "capture.lua", lineno = 21 })
    warnings.warn("captured two", "CaptureWarning", 1,
      { filename = "capture.lua", lineno = 22 })
    return "done"
  end, { record = true })
  assert_eq(result, "done")
  assert_eq(#records, 2)
  assert_eq(records[1].message, "captured one")
  assert_eq(records[2].category, "CaptureWarning")
  assert_true(records[1].filename:find("capture.lua", 1, true) ~= nil)
  assert_eq(#warnings._filters, 1)
  local external = {}
  local value = warnings.catch_warnings(function()
    warnings.simplefilter("always")
    warnings.warn("external record")
    return 7
  end, { records = external })
  assert_eq(value, 7)
  assert_eq(#external, 1)
  assert_error(function()
    warnings.catch_warnings(function()
      warnings.warn("should error")
    end, { record = "yes" })
  end, "boolean")
end)

test("assert_warns detects warnings and returns callback results", function()
  local value = numlua.testing.assert_warns(function(x)
    numlua.warnings.warn("expected warning", "ExpectedWarning")
    return x * 2
  end, 5)
  assert_eq(value, 10)
  assert_error(function()
    numlua.testing.assert_warns(function() return 1 end)
  end, "did not emit")
  assert_error(function() numlua.testing.assert_warns(5) end, "function")
end)

test("assert_no_warnings fails when warnings are emitted", function()
  local value = numlua.testing.assert_no_warnings(function(a, b)
    return a + b
  end, 2, 3)
  assert_eq(value, 5)
  assert_error(function()
    numlua.testing.assert_no_warnings(function()
      numlua.warnings.warn("unexpected")
    end)
  end, "emitted")
  assert_error(function() numlua.testing.assert_no_warnings("x") end,
    "function")
end)

test("assert_array_compare applies scalar comparison and checks shape/dtype",
  function()
    local testing = numlua.testing
    assert_true(testing.assert_array_compare(function(x, y) return x <= y end,
      { 1, 2, 3 }, { 1, 3, 3 }))
    assert_true(testing.assert_array_compare(function(x, y)
      return math.abs(x - y) < 1e-6
    end, { { 1.0, 0 / 0 } }, { { 1.0, 0 / 0 } }))
    assert_error(function()
      testing.assert_array_compare(function(x, y) return x == y end,
        { 1, 2 }, { 1, 3 }, { header = "Mismatch", err_msg = "custom" })
    end, "custom")
    assert_error(function()
      testing.assert_array_compare(function(x, y) return x == y end,
        { 1, 2 }, { 1, 2, 3 })
    end, "shapes are not equal")
    assert_error(function()
      testing.assert_array_compare(function(x, y) return x == y end,
        numlua.array({ 1, 2 }, { dtype = "float64" }),
        numlua.array({ 1, 2 }, { dtype = "float32" }), { strict = true })
    end, "dtypes are not equal")
    assert_error(function()
      testing.assert_array_compare(function(x, y) return x == y end,
        { 1 }, { 1 }, { bogus = true })
    end, "unknown option")
  end)
