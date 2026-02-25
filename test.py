from models.networks import HyperParameters,create_dataloader,print_current_losses,save_test_results
from models.model import EmbroiderySysthesisModel
if __name__=="__main__":
    in_ch=3
    out_ch=3
    ngf=64
    dataset_root="dataset_test"
    hyper_parameters=HyperParameters(batch_size=1)
    model=EmbroiderySysthesisModel(in_ch=in_ch,out_ch=out_ch,ngf=ngf,isTrain=False)
    load_epoch="200"
    model.set_up(load_epoch=load_epoch)
    dataloader=create_dataloader(dataset_root,hyper_parameters.batch_size,isTrain=False)
    for data in dataloader:
        model.set_test_input(data)
        model.test()
        save_test_results(model.get_current_results(),load_epoch)
    