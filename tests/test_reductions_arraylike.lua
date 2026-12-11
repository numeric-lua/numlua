--
-- Array-like inputs for basic reductions.
--

local numlua = require("numlua")

test("sum accepts a table", function()
  assert_eq(numlua.sum({ 1, 2, 3 }):item(), 6)
end)

test("mean accepts a table", function()
  assert_near(numlua.mean({ 1, 2, 3 }):item(), 2, 1e-6)
end)

test("prod accepts a table", function()
  assert_eq(numlua.prod({ 2, 3, 4 }):item(), 24)
end)

test("max accepts a table", function()
  assert_eq(numlua.max({ 1, 5, 3 }):item(), 5)
end)

test("min accepts a table", function()
  assert_eq(numlua.min({ 4, 1, 3 }):item(), 1)
end)
