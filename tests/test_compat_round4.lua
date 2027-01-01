--
-- NumPy constants, legacy error objects, decorators, doc aliases, complex fmt.
--

local numlua = require("numlua")
local torch = require("torch")

test("NumPy constants and newaxis sentinel are exposed", function()
  assert_eq(numlua.Inf, math.huge)
  assert_eq(numlua.Infinity, math.huge)
  assert_eq(numlua.infty, math.huge)
  assert_eq(numlua.PINF, math.huge)
  assert_eq(numlua.NINF, -math.huge)
  assert_true(numlua.NAN ~= numlua.NAN)
  assert_true(numlua.NaN ~= numlua.NaN)
  assert_true(numlua.nan ~= numlua.nan)
  assert_eq(numlua.PZERO, 0)
  assert_true(numlua.newaxis ~= nil)
  assert_eq(tostring(numlua.newaxis), "newaxis")
end)

test("geterrobj/seterrobj round-trip legacy error state", function()
  local previous = numlua.geterrobj()
  local callback = function() end
  numlua.seterrobj({ 1234, { divide = "raise", over = "warn",
    under = "ignore", invalid = "call" }, callback })
  local current = numlua.geterrobj()
  assert_eq(current[1], 1234)
  assert_eq(numlua.getbufsize(), 1234)
  assert_eq(current.divide, "raise")
  assert_eq(current.over, "warn")
  assert_eq(current.under, "ignore")
  assert_eq(current.invalid, "call")
  assert_eq(current[3], callback)
  numlua.seterrobj(previous)
  assert_eq(numlua.getbufsize(), previous[1])
  assert_error(function() numlua.seterrobj({}) end, "at least")
  assert_error(function() numlua.seterrobj({ 1, 1.5 }) end, "errormask")
end)

test("deprecate decorators wrap callbacks and validate arguments", function()
  local decorator = numlua.deprecate("old API")
  local wrapped = decorator(function(a, b) return a + b, a * b end)
  local sum, product = wrapped(3, 4)
  assert_eq(sum, 7)
  assert_eq(product, 12)
  local other = numlua.deprecate_with_doc("old doc")(function(x)
    return x * 2
  end)
  assert_eq(other(5), 10)
  assert_error(function() numlua.deprecate(5) end, "message")
  assert_error(function() decorator(5) end, "function")
end)

test("top-level add_newdoc/add_newdoc_ufunc delegate docstring storage",
  function()
    local namespace = {}
    local target = {}
    assert_eq(numlua.add_newdoc(namespace, target, "target docs"), nil)
    assert_eq(target.__doc__, "target docs")
    local fake = function() end
    assert_eq(numlua.add_newdoc_ufunc(fake, "ufunc docs"), nil)
    assert_eq(numlua._docstrings[tostring(fake)], "ufunc docs")
    assert_error(function() numlua.add_newdoc_ufunc(fake, 5) end, "doc")
    assert_error(function() numlua.add_newdoc_ufunc(5, "x") end, "ufunc")
  end)

test("savetxt complex fmt accepts 2*ncol row placeholders", function()
  local path = TMPDIR .. "/complex-row-fmt.txt"
  local tensor = torch.complex(
    torch.tensor({ { 1, 3 }, { -5, 7 } }, { dtype = "float64" }),
    torch.tensor({ { 2, -4 }, { 6, -8 } }, { dtype = "float64" }))
  local fmt = "%.1f%+.1fj;%.1f%+.1fj"
  assert_true(numlua.savetxt(path, tensor, { fmt = fmt }))
  local handle = assert(io.open(path, "r"))
  local text = handle:read("*a")
  handle:close()
  assert_eq(text, "1.0+2.0j;3.0-4.0j\n-5.0+6.0j;7.0-8.0j\n")
  os.remove(path)
  assert_error(function()
    numlua.savetxt(TMPDIR .. "/complex-row-bad.txt", tensor,
      { fmt = "%.1f%.1f%.1f" })
  end, "fmt")
end)
