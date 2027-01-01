--
-- linalg.kron N-D/complex, format_parser, and testing utility helpers.
--

local numlua = require("numlua")
local torch = require("torch")

test("linalg.kron supports mixed ranks, N-D, and complex operands", function()
  local a = numlua.array({ 1, 2 }, { dtype = "float64" })
  local b = numlua.array({ { 3, 4 }, { 5, 6 } }, { dtype = "float64" })
  local mixed = numlua.linalg.kron(a, b)
  assert_shape(mixed, { 2, 4 })
  assert_near(mixed:totable(), numlua.kron(a, b):totable(), 1e-9)
  local cube_a = numlua.arange(8, { dtype = "float64" }):reshape(2, 2, 2)
  local cube_b = numlua.ones(2, 2, 2, { dtype = "float64" })
  local cube = numlua.linalg.kron(cube_a, cube_b)
  assert_shape(cube, { 4, 4, 4 })
  assert_near(cube:sum():item(), cube_a:sum():item() * 8, 1e-9)
  local ca = torch.complex(torch.tensor({ { 1, 2 } }, { dtype = "float64" }),
    torch.tensor({ { 3, 4 } }, { dtype = "float64" }))
  local cb = torch.complex(torch.tensor({ { 5 }, { 6 } }, { dtype = "float64" }),
    torch.tensor({ { 7 }, { 8 } }, { dtype = "float64" }))
  local complex_kron = numlua.linalg.kron(ca, cb)
  assert_true(complex_kron:is_complex())
  assert_shape(complex_kron, { 2, 2 })
  assert_true(complex_kron:sub(numlua.kron(ca, cb)):abs():max():item() <
    1e-12)
  assert_error(function()
    numlua.linalg.kron(numlua.zeros(2), "bad")
  end, "expects a tensor")
end)

test("format_parser exposes metadata and parses delimited columns", function()
  local parser = numlua.format_parser("i4,f8,c16,b1",
    "i, x, z, flag", nil, true, "<")
  assert_near(parser.names, { "i", "x", "z", "flag" })
  assert_near(parser.titles, { "i", "x", "z", "flag" })
  assert_near(parser.formats,
    { "int32", "float64", "complex128", "bool" })
  assert_eq(parser.dtype.names[2], "x")
  assert_eq(parser.aligned, true)
  assert_eq(parser.byteorder, "<")
  local columns = parser:parse("1,2.5,3+4j,True\n2,3.5,5-6j,False\n", ",")
  assert_dtype(columns.i, "int32")
  assert_dtype(columns.x, "float64")
  assert_dtype(columns.z, "complex128")
  assert_dtype(columns.flag, "bool")
  assert_tensor(columns.i, { 1, 2 })
  assert_near(columns.x:totable(), { 2.5, 3.5 }, 1e-9)
  assert_near(columns.z:real():totable(), { 3, 5 }, 1e-9)
  assert_near(columns.z:imag():totable(), { 4, -6 }, 1e-9)
  assert_tensor(columns.flag, { true, false })
  local defaults = numlua.format_parser({ "f4", "f8" })
  assert_near(defaults.names, { "f0", "f1" })
  local whitespace = defaults:parse("1 2\n3 4\n", " ")
  assert_near(whitespace.f0:totable(), { 1, 3 }, 1e-6)
  assert_error(function() numlua.format_parser("") end, "non-empty")
  assert_error(function() numlua.format_parser({ "f8", "f8" },
    { "x", "x" }) end, "duplicate")
  assert_error(function()
    numlua.format_parser({ "f8" }):parse("1,2", ",")
  end, "fields")
  assert_error(function() numlua.format_parser({ "U5" }) end, "format")
end)

test("build_err_msg and print_assert_equal report array mismatches",
  function()
    local message = numlua.testing.build_err_msg(
      { numlua.array({ 1, 2 }), numlua.array({ 1, 3 }) },
      { err_msg = "values differ", header = "Mismatch",
        precision = 4 })
    assert_true(message:find("Mismatch", 1, true) ~= nil)
    assert_true(message:find("values differ", 1, true) ~= nil)
    assert_true(message:find("shape 2", 1, true) ~= nil)
    local original_print = print
    local captured
    print = function(...) captured = table.concat({ ... }, " ") end
    local ok, err = pcall(function()
      return numlua.testing.print_assert_equal("not equal",
        numlua.array({ 1 }), numlua.array({ 2 }))
    end)
    print = original_print
    assert_true(ok, tostring(err))
    assert_true(captured:find("not equal", 1, true) ~= nil)
  end)

test("jiffies, memusage, and decorate_methods helpers work", function()
  assert_eq(type(numlua.testing.jiffies()), "number")
  assert_true(numlua.testing.memusage() > 0)
  local decorated = {}
  local class = {
    test_alpha = function(x) return "alpha:" .. tostring(x) end,
    test_beta = function(x) return "beta:" .. tostring(x) end,
    helper = function(x) return "helper:" .. tostring(x) end,
  }
  numlua.testing.decorate_methods(class, function(fn)
    return function(...)
      decorated[#decorated + 1] = true
      return fn(...)
    end
  end)
  assert_eq(class.test_alpha(1), "alpha:1")
  assert_eq(class.test_beta(2), "beta:2")
  assert_eq(class.helper(3), "helper:3")
  assert_eq(#decorated, 2)
  assert_error(function() numlua.testing.decorate_methods(5, function() end)
    end, "table")
  assert_error(function() numlua.testing.decorate_methods({}, 5) end,
    "function")
end)

test("break_cycles and assert_no_gc_cycles run callbacks", function()
  assert_eq(numlua.testing.break_cycles(), nil)
  local values = numlua.testing.assert_no_gc_cycles(function(a, b)
    return a + b, a * b
  end, 3, 4)
  assert_eq(values, 7)
  assert_error(function()
    numlua.testing.assert_no_gc_cycles(function() error("fail") end)
  end, "fail")
  assert_error(function()
    numlua.testing.assert_no_gc_cycles(5)
  end, "function")
end)
