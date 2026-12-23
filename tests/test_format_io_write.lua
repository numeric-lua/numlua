--
-- numlua.lib.format descriptor and header-writing helpers.
--

local numlua = require("numlua")
local format = numlua.lib.format

test("format.dtype_to_descr/descr_to_dtype round-trip", function()
  assert_eq(format.dtype_to_descr("float64"), "<f8")
  assert_eq(format.dtype_to_descr("int8"), "|i1")
  assert_eq(format.dtype_to_descr("bool"), "|b1")
  assert_eq(#format.dtype_to_descr(numlua.zeros(2, 2)), 3)
  assert_eq(format.descr_to_dtype("<f8"), "float64")
  assert_eq(format.descr_to_dtype("|b1"), "bool")
  assert_eq(format.descr_to_dtype("=f4"), "float32")
  assert_error(function() format.dtype_to_descr("uint64") end,
    "unsupported dtype")
  assert_error(function() format.descr_to_dtype(">f8") end, "big-endian")
  assert_error(function() format.descr_to_dtype("<c16") end,
    "unsupported descr")
end)

test("format.write_array_header_1_0 writes to handles and paths", function()
  local path = TMPDIR .. "/format-write-header1.npy"
  local handle = assert(io.open(path, "wb"))
  handle:write(format.magic(1, 0))
  assert_eq(format.write_array_header_1_0(handle, {
    shape = { 2, 3 }, fortran_order = false, descr = "<f8",
  }), true)
  handle:close()
  local major, minor = format.read_magic(path)
  assert_eq(major, 1)
  assert_eq(minor, 0)
  local shape, fortran, dtype = format.read_array_header_1_0(path)
  assert_near(shape, { 2, 3 })
  assert_eq(fortran, false)
  assert_eq(dtype, "float64")
  local direct = TMPDIR .. "/format-write-header1-direct.npy"
  format.write_array_header_1_0(direct, {
    shape = { 4 }, fortran_order = true, descr = "<i4",
  })
  local dshape, dfortran, ddtype = format.read_array_header_1_0(direct)
  assert_near(dshape, { 4 })
  assert_eq(dfortran, true)
  assert_eq(ddtype, "int32")
end)

test("format.write_array_header_2_0 writes path headers", function()
  local path = TMPDIR .. "/format-write-header2.npy"
  format.write_array_header_2_0(path, {
    shape = {}, fortran_order = false, descr = "<f8",
  })
  local major, minor = format.read_magic(path)
  assert_eq(major, 2)
  assert_eq(minor, 0)
  local shape, fortran, dtype = format.read_array_header_2_0(path)
  assert_eq(#shape, 0)
  assert_eq(fortran, false)
  assert_eq(dtype, "float64")
end)

test("format.write_array_header validates data", function()
  assert_error(function()
    format.write_array_header_1_0(TMPDIR .. "/bad.npy", { shape = { -1 },
      fortran_order = false, descr = "<f8" })
  end, "non-negative")
  assert_error(function()
    format.write_array_header_1_0(TMPDIR .. "/bad.npy", { shape = { 1 },
      fortran_order = 1, descr = "<f8" })
  end, "boolean")
  assert_error(function()
    format.write_array_header_1_0(TMPDIR .. "/bad.npy", { shape = { 1 },
      fortran_order = false, descr = "<c16" })
  end, "unsupported descr")
end)

test("format.write_array writes full NPY arrays", function()
  local path = TMPDIR .. "/format-write-array.npy"
  local t = numlua.array({ { 1.5, 2.5 }, { 3.5, 4.5 } },
    { dtype = "float64" })
  assert_eq(format.write_array(path, t, { version = 2 }), true)
  assert_eq(format.read_magic(path), 2)
  local loaded = numlua.load(path)
  assert_tensor(loaded, { { 1.5, 2.5 }, { 3.5, 4.5 } })
  local handle = assert(io.open(path, "rb"))
  local hmajor, hminor = format.read_magic(handle)
  assert_eq(hmajor, 2)
  assert_eq(hminor, 0)
  local shape, fortran, dtype = format.read_array_header_2_0(handle)
  handle:close()
  assert_near(shape, { 2, 2 })
  assert_eq(fortran, false)
  assert_eq(dtype, "float64")
end)
