--
-- tobytes encoding.
--

local numlua = require("numlua")

test("tobytes encodes byte dtypes", function()
  local data = numlua.tobytes(numlua.array({ 1, 2, 255 },
    { dtype = "uint8" }))
  assert_eq(data, "\1\2\255")
  local signed = numlua.tobytes(numlua.array({ -1, 127 },
    { dtype = "int8" }))
  assert_eq(signed, "\255\127")
end)

test("tobytes encodes multi-byte integers", function()
  assert_eq(numlua.tobytes(numlua.array({ 1, -1 },
    { dtype = "int16" })), "\1\0\255\255")
  assert_eq(numlua.tobytes(numlua.array({ 1, -1 },
    { dtype = "int32" })), "\1\0\0\0\255\255\255\255")
end)

test("tobytes encodes bool", function()
  assert_eq(numlua.tobytes(numlua.array({ true, false },
    { dtype = "bool" })), "\1\0")
end)

test("tobytes encodes float32 and round-trips", function()
  assert_eq(numlua.tobytes(numlua.array({ 1.0 },
    { dtype = "float32" })), "\0\0\128\63")
  local restored = numlua.frombuffer(
    numlua.tobytes(numlua.array({ -2.5 }, { dtype = "float32" })),
    "float32")
  assert_near(restored:get(1), -2.5, 1e-6)
end)

test("tobytes encodes float64 and validates dtypes", function()
  assert_eq(numlua.tobytes(numlua.array({ -2.5 },
    { dtype = "float64" })), "\0\0\0\0\0\0\4\192")
  local restored = numlua.frombuffer(
    numlua.tobytes(numlua.array({ 1.25 }, { dtype = "float64" })),
    "float64")
  assert_near(restored:get(1), 1.25, 0)
  assert_error(function()
    numlua.tobytes(numlua.array({ 1 }, { dtype = "int64" }), "bad")
  end, "order")
end)
