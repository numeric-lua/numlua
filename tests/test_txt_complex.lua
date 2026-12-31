--
-- Complex text I/O: savetxt/loadtxt/genfromtxt/fromstring/fromregex.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("savetxt writes complex values in NumPy parentheses notation", function()
  local path = TMPDIR .. "/complex-savetxt.txt"
  local values = complex_from({ 1, 3 }, { 2, -4 })
  assert_true(numlua.savetxt(path, values))
  local handle = assert(io.open(path, "r"))
  local text = handle:read("*a")
  handle:close()
  assert_eq(text, "(1+2j) (3-4j)\n")
  local loaded = numlua.loadtxt(path, { dtype = "complex128" })
  assert_dtype(loaded, "complex128")
  assert_shape(loaded, { 2 })
  assert_near(loaded:real():totable(), { 1, 3 }, 1e-9)
  assert_near(loaded:imag():totable(), { 2, -4 }, 1e-9)
  os.remove(path)

  local formatted = TMPDIR .. "/complex-savetxt-fmt.txt"
  local matrix = complex_from({ { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } })
  assert_true(numlua.savetxt(formatted, matrix, { fmt = "%.2f", delimiter = "," }))
  handle = assert(io.open(formatted, "r"))
  text = handle:read("*a")
  handle:close()
  assert_eq(text, "(1.00+5.00j),(2.00+6.00j)\n(3.00+7.00j),(4.00+8.00j)\n")
  local roundtrip = numlua.loadtxt(formatted, {
    delimiter = ",", dtype = "complex128",
  })
  assert_shape(roundtrip, { 2, 2 })
  assert_near(roundtrip:imag():get(2, 1), 7, 1e-9)
  os.remove(formatted)
  assert_error(function()
    numlua.savetxt(TMPDIR .. "/complex-bad-fmt.txt", values,
      { fmt = "%.2f %.2f %.2f" })
  end, "fmt")
end)

test("loadtxt parses complex literals and preserves complex dtypes", function()
  local path = TMPDIR .. "/complex-loadtxt.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("(1+2j);3-4j\n2j;-j\n")
  handle:close()
  local loaded = numlua.loadtxt(path, {
    delimiter = ";", dtype = "complex128",
  })
  assert_dtype(loaded, "complex128")
  assert_shape(loaded, { 2, 2 })
  assert_near(loaded:real():totable(), { { 1, 3 }, { 0, 0 } }, 1e-9)
  assert_near(loaded:imag():totable(), { { 2, -4 }, { 2, -1 } }, 1e-9)
  local usecol = numlua.loadtxt(path, {
    delimiter = ";", dtype = "complex64", usecols = { 2 },
  })
  assert_dtype(usecol, "complex64")
  assert_near(usecol:imag():totable(), { -4, -1 }, 1e-5)
  local scalar_file = TMPDIR .. "/complex-loadtxt-errors.txt"
  handle = assert(io.open(scalar_file, "w"))
  handle:write("(1+2j) bad\n")
  handle:close()
  assert_error(function()
    numlua.loadtxt(scalar_file, { delimiter = " ", dtype = "complex128" })
  end, "invalid number")
  os.remove(path)
  os.remove(scalar_file)
  local fmt_path = TMPDIR .. "/complex-fmt.txt"
  assert_true(numlua.savetxt(fmt_path, complex_from({ 1 }, { 2 }),
    { fmt = "%.2f" }))
  local bad = numlua.loadtxt(fmt_path, { dtype = "complex128" })
  assert_true(bad:is_complex())
  os.remove(fmt_path)
end)

test("genfromtxt parses complex columns and missing/filling values", function()
  local path = TMPDIR .. "/complex-genfromtxt.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("1+2j NA\n3-4j 5j\n")
  handle:close()
  local loaded = numlua.genfromtxt(path, {
    dtype = "complex128", missing_values = "NA",
    filling_values = "7+8j",
  })
  assert_dtype(loaded, "complex128")
  assert_shape(loaded, { 2, 2 })
  assert_near(loaded:real():totable(), { { 1, 7 }, { 3, 0 } }, 1e-9)
  assert_near(loaded:imag():totable(), { { 2, 8 }, { -4, 5 } }, 1e-9)
  local default_fill = numlua.genfromtxt(path, {
    dtype = "complex128", missing_values = "NA",
  })
  assert_dtype(default_fill, "complex128")
  assert_true(default_fill:real():get(1, 2) ~= default_fill:real():get(1, 2))
  assert_near(default_fill:imag():get(1, 2), 0, 1e-9)
  local named = numlua.genfromtxt(path, {
    dtype = "complex64", missing_values = "NA",
    filling_values = "7+8j", names = { "a", "b" },
  })
  assert_dtype(named.a, "complex64")
  assert_near(named.a:imag():get(2), -4, 1e-5)
  assert_near(named.b:imag():get(1), 8, 1e-5)
  os.remove(path)
  assert_error(function()
    numlua.genfromtxt(path, { dtype = "complex128" })
  end, "open")
end)

test("fromstring parses complex text into complex tensors", function()
  local values = numlua.fromstring("(1+2j),3-4j,j", "complex128", nil, ",")
  assert_dtype(values, "complex128")
  assert_shape(values, { 3 })
  assert_near(values:real():totable(), { 1, 3, 0 }, 1e-9)
  assert_near(values:imag():totable(), { 2, -4, 1 }, 1e-9)
  local limited = numlua.fromstring("1+1j 2+2j", "complex64", 1, " ")
  assert_dtype(limited, "complex64")
  assert_shape(limited, { 1 })
  local empty = numlua.fromstring("", "complex128", 0, ",")
  assert_dtype(empty, "complex128")
  assert_shape(empty, { 0 })
  assert_error(function()
    numlua.fromstring("bad", "complex128", nil, ",")
  end, "cannot parse")
end)

test("fromregex parses complex captures", function()
  local path = TMPDIR .. "/complex-fromregex.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("1+2j 3-4j 5j")
  handle:close()
  local values = numlua.fromregex(path, "([%d%+%-j]+)",
    "complex128")
  assert_dtype(values, "complex128")
  assert_near(values:real():totable(), { 1, 3, 0 }, 1e-9)
  assert_near(values:imag():totable(), { 2, -4, 5 }, 1e-9)
  handle = assert(io.open(path, "w"))
  handle:write("1+2j,3+4j;5+6j,7+8j")
  handle:close()
  local rows = numlua.fromregex(path, "([%d%+%-j]+),([%d%+%-j]+)",
    { "complex128", "complex128" })
  assert_dtype(rows, "complex128")
  assert_shape(rows, { 2, 2 })
  assert_near(rows:real():totable(), { { 1, 3 }, { 5, 7 } }, 1e-9)
  assert_near(rows:imag():totable(), { { 2, 4 }, { 6, 8 } }, 1e-9)
  handle = assert(io.open(path, "w"))
  handle:write("bad")
  handle:close()
  assert_error(function()
    numlua.fromregex(path, "([%a]+)", "complex128")
  end, "cannot parse")
  os.remove(path)
end)
