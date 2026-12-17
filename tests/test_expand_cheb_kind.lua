--
-- expand_dims, chebwin, sort kinds, finfo fields.
--

local numlua = require("numlua")

test("expand_dims supports axis numbers and tables", function()
  assert_shape(numlua.expand_dims({ 1, 2 }, 1), { 1, 2 })
  assert_shape(numlua.expand_dims({ 1, 2 }, -1), { 2, 1 })
  assert_shape(numlua.expand_dims({ 1, 2 }, { 1, 3 }), { 1, 2, 1 })
end)

test("chebwin has symmetric unit peak", function()
  local window = numlua.chebwin(5, 50)
  assert_near(window:get(1), 0.20549, 1e-5)
  assert_near(window:get(3), 1, 1e-9)
  assert_near(window:get(5), window:get(1), 1e-9)
  assert_tensor(numlua.chebwin(5, 0), { 1, 1, 1, 1, 1 })
end)

test("sort accepts kind argument", function()
  assert_tensor(numlua.sort({ 3, 1, 2 }, nil, nil, nil, "stable"),
    { 1, 2, 3 })
  assert_error(function() numlua.sort({ 1 }, nil, nil, nil, "bad") end,
    "kind")
end)

test("argsort accepts kind string in stable slot", function()
  assert_tensor(numlua.argsort({ 3, 1, 2 }, nil, nil, "stable"),
    { 2, 3, 1 })
end)

test("finfo includes NumPy fields", function()
  local info = numlua.finfo("float32")
  assert_eq(info.machep, -23)
  assert_eq(info.negep, -24)
  assert_eq(info.precision, 6)
  assert_eq(info.nmant, 23)
end)
