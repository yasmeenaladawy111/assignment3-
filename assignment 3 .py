# -------- Functions --------

def exp(x):
    e = 2.718281828
    return e ** x

def sigmoid(x):
    return 1 / (1 + exp(-x))

def tanh(x):
    ex = exp(x)
    enx = exp(-x)
    return (ex - enx) / (ex + enx)


# -------- Weights --------

Wf = 0.5
Whf = 0.1

Wi = 0.6
Whi = 0.2

Wc = 0.7
Whc = 0.3

Wo = 0.8
Who = 0.4

Wy = 4


# -------- Initial states --------

h = 0
C = 0

X = [1,2,3,4]


for t in range(len(X)):

    x = X[t]

    print("\n")
    print("Time Step",t+1,"   Input =",x)
    print("=")

    # Forget Gate
    zf = Wf*x + Whf*h
    f = sigmoid(zf)

    print("\nForget Gate")
    print("z =",Wf,"*",x,"+",Whf,"*",round(h,3),"=",round(zf,3))
    print("f = sigmoid(z) =",round(f,3))


    # Input Gate
    zi = Wi*x + Whi*h
    i = sigmoid(zi)

    print("\nInput Gate")
    print("z =",Wi,"*",x,"+",Whi,"*",round(h,3),"=",round(zi,3))
    print("i = sigmoid(z) =",round(i,3))


    # Candidate Cell
    zc = Wc*x + Whc*h
    C_tilde = tanh(zc)

    print("\nCandidate Cell State")
    print("z =",Wc,"*",x,"+",Whc,"*",round(h,3),"=",round(zc,3))
    print("C~ = tanh(z) =",round(C_tilde,3))


    # Cell Update
    C_new = f*C + i*C_tilde

    print("\nCell State Update")
    print("C =",round(f,3),"*",round(C,3),"+",round(i,3),"*",round(C_tilde,3))
    print("C =",round(C_new,3))

    C = C_new


    # Output Gate
    zo = Wo*x + Who*h
    o = sigmoid(zo)

    print("\nOutput Gate")
    print("z =",Wo,"*",x,"+",Who,"*",round(h,3),"=",round(zo,3))
    print("o = sigmoid(z) =",round(o,3))


    # Hidden State
    h_new = o * tanh(C)

    print("\nHidden State")
    print("h =",round(o,3),"* tanh(",round(C,3),")")
    print("h =",round(h_new,3))

    h = h_new


# -------- Final Prediction --------

print("\n")
print("Final Prediction")
print("=")

y = Wy*h

print("y = Wy * h")
print("y =",Wy,"*",round(h,3))
print("y =",round(y,3))