--
-- Array-like element inputs for joining helpers.
--

local numlua = require("numlua")

test("concatenate accepts tables", function()
  assert_tensor(numlua.concatenate({ { 1, 2 }, { 3 } }), { 1, 2, 3 })
end)

test("stack accepts tables", function()
  assert_tensor(numlua.stack({ { 1, 2 }, { 3, 4 } }),
    { { 1, 2 }, { 3, 4 } })
end)

test("vstack accepts tables", function()
  assert_shape(numlua.vstack({ { 1, 2 }, { 3, 4 } }), { 2, 2 })
end)

test("hstack accepts tables", function()
  assert_tensor(numlua.hstack({ { 1 }, { 2 } }), { 1, 2 })
end)

test("dstack accepts tables", function()
  assert_shape(numlua.dstack({ { 1, 2 }, { 3, 4 } }), { 1, 2, 2 })
end)
