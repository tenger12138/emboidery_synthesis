from models.networks import HyperParameters,create_dataloader,print_current_losses,save_current_results
from models.model import EmbroiderySysthesisModel

if __name__=="__main__":
    in_ch=3
    out_ch=3
    ngf=64
    dataset_root="dataset"
    num_epoch=200
    hyper_parameters=HyperParameters(start_epoch=1,num_epoch=num_epoch,batch_size=2)
    model=EmbroiderySysthesisModel(in_ch=in_ch,out_ch=out_ch,ngf=ngf)
    model.set_up(total_epoch=num_epoch)
    dataloader=create_dataloader(dataset_root,hyper_parameters.batch_size)
    total_iteration=0
    for epoch in range(hyper_parameters.start_apoch,hyper_parameters.num_epoch+1):
        epoch_iteration=0
        for data in dataloader:
            total_iteration+=hyper_parameters.batch_size
            epoch_iteration+=hyper_parameters.batch_size
            model.set_input(data)
            model.optimize_parameters()
            if total_iteration % hyper_parameters.print_freq==0:
                current_losses,D_strong,G_strong=model.get_current_losses()
                print_current_losses(epoch,epoch_iteration,current_losses,D_strong,G_strong)
            if total_iteration % hyper_parameters.save_latest_freq==0:
                model.save_networks("latest")
            if total_iteration % hyper_parameters.display_freq==0:
                save_current_results(model.get_current_results(),epoch)
            
        if epoch % hyper_parameters.save_epoch_freq==0:
            model.save_networks("latest")
            model.save_networks(epoch)